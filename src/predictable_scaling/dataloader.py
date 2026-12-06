import lance
import random
import time
import torch
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import DataLoader, DistributedSampler, IterableDataset, get_worker_info
from flock.hub import s3
from transformers import AutoTokenizer
from itertools import islice, batched

class SequentialLanceDataset(IterableDataset):
    def __init__(self, uri, rank, world_size, version=1, column="text", 
                 buffer_size=4096, seed=0, read_batch_size=256, split="train", 
                 num_eval_fragment=2, eval_rows=2048, skip: dict[int, int] | None = None,
                 shuffle: bool=True, block_rows: int=0, prefetch: int=2, reverse: bool=False):
        if split not in ("train", "eval"):
            raise ValueError("split must be train or eval")
        
        self.uri: str = uri
        self.rank: int = rank
        self.world_size: int = world_size
        self.version: int = version
        self.column: str = column
        self.buffer_size: int = buffer_size
        self.seed: int = seed
        self.read_batch_size: int = read_batch_size
        self.split: str = split
        self.num_eval_fragment: int = num_eval_fragment
        self.eval_rows: int = eval_rows
        self.skip = skip # a dictionary of [shard: how many fragment (or block, with block_rows) to skip]
        self.shuffle = shuffle
        self.block_rows = block_rows # > 0: global block shuffle instead of per-fragment streaming
        self.prefetch = prefetch     # blocks read ahead per worker in block mode
        self.reverse = reverse

    def _read_block(self, fragment, offset, budget_s=25 * 60):
        """One contiguous block; S3 has had ~25 min windows of 404/connection errors, so keep
        retrying for up to budget_s (must stay under the 30 min NCCL timeout in main.py)."""
        start, attempt = time.monotonic(), 0
        while True:
            try:
                t = fragment.to_table(columns=[self.column], offset=offset, limit=self.block_rows)
                return t.column(0).to_pylist()
            except (OSError, ValueError) as e:
                waited = time.monotonic() - start
                if waited > budget_s:
                    raise
                print(f"[data] block read failed ({type(e).__name__}), retry {attempt} after {waited:.0f}s", flush=True)
                time.sleep(min(60, 5 * 2 ** attempt))
                attempt += 1

    def _blocks(self, frags, shard, num_shards):
        """Global block shuffle. Every fragment is cut into block_rows-row blocks, all blocks are
        permuted once with the same seed on every worker, and dealt round-robin to the shards.
        A fragment is one source file (one CC dump), so this mixes many files at any moment
        instead of streaming one file per shard."""
        B = self.block_rows
        sizes = torch.tensor([f.metadata.physical_rows for f in frags]) # manifest only, no IO
        nblk = (sizes + B - 1) // B
        frag_of = torch.repeat_interleave(torch.arange(len(frags)), nblk)
        offset = torch.cat([torch.arange(n) * B for n in nblk.tolist()])
        g = torch.Generator().manual_seed(self.seed)
        perm = torch.randperm(len(frag_of), generator=g)
        if self.reverse:             # same permutation, read from the far end: disjoint from the forward run
            perm = perm.flip(0)
        order = perm[shard::num_shards].tolist()

        def read(b):
            return self._read_block(frags[frag_of[b]], int(offset[b]))

        todo = iter(range((self.skip or {}).get(shard, 0), len(order)))
        with ThreadPoolExecutor(self.prefetch) as ex:
            pending = deque((i, ex.submit(read, order[i])) for i in islice(todo, self.prefetch))
            while pending:
                i, fut = pending.popleft()
                if (j := next(todo, None)) is not None:
                    pending.append((j, ex.submit(read, order[j])))
                for text in fut.result():
                    yield {self.column: text, "_frag": i} # block index in this shard's list; resume skips by it

    def _read(self, fragments):
        for fragment in fragments:
            for batch in fragment.to_batches(columns = [self.column], batch_size = self.read_batch_size, io_buffer_size=128 * 1024 * 1024):
                yield from batch.to_pylist()
    
    def _rows(self, shard, num_shards):
        ds = lance.dataset(self.uri, version=self.version, storage_options={"client_max_retries": "10", "client_retry_timeout": "600"})
        fragments = ds.get_fragments()
        if self.shuffle:
            random.Random(self.seed).shuffle(fragments)

        if self.split == "train" and self.shuffle and self.block_rows > 0:
            yield from self._blocks(fragments[self.num_eval_fragment:], shard, num_shards)
        elif self.split == "train":
            frags = fragments[self.num_eval_fragment:][shard::num_shards]
            start = (self.skip or {}).get(shard, 0)
            for i in range(start, len(frags)):
                for row in self._read([frags[i]]):
                    row["_frag"] = i # make sure the index keep on after skip
                    yield row
        elif self.split == "eval":
            # num_eval_fragment may be smaller than number of workers. so we slice by rows to ensure each worker gets some.
            # and limit the number of total rows for evaluation. make sure total row same when scaling.
            rows = islice(self._read(fragments[:self.num_eval_fragment]), self.eval_rows)
            yield from islice(rows, shard, None, num_shards)
        else:
            raise ValueError("Invalid split: expected 'train' or 'eval' but got " + self.split)

    def __iter__(self):
        info = get_worker_info()
        worker_id, num_workers = (info.id, info.num_workers) if info else (0, 1)
        shard = self.rank * num_workers + worker_id
        if not self.shuffle:  # no shuffle buffer either: it would mix the warmup fragments with later ones
            for row in self._rows(shard, self.world_size * num_workers):
                row["_shard"], row["_pos"] = shard, row.get("_frag", 0)
                yield row
            return

        rng = random.Random(self.seed + shard + 1)
        buffer, cur = [], 0
        for row in self._rows(shard, self.world_size * num_workers):
            cur = row.get("_frag", 0)
            if len(buffer) < self.buffer_size:
                buffer.append(row)
                continue
            j = rng.randrange(self.buffer_size)
            out = buffer[j]
            out["_shard"], out["_pos"] = shard, cur
            yield out
            buffer[j] = row
        rng.shuffle(buffer)
        for out in buffer:
            out["_shard"], out["_pos"] = shard, cur
            yield out

class PackedDataset(IterableDataset):
    def __init__(self, base: SequentialLanceDataset, tokenizer, seq_len=8192, column="text", tokenize_batch=256):
        self.base = base
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.column = column
        self.tokenize_batch = tokenize_batch

    def __iter__(self):
        eos = self.tokenizer.eos_token_id
        L = self.seq_len
        buffer: list[int] = []
        pos: list[int] = []
        for row in batched(self.base, self.tokenize_batch):
            shard, frag = row[-1]["_shard"], row[-1]["_pos"]
            enc = self.tokenizer([r[self.column] for r in row])["input_ids"]
            for ids in enc:
                ids.append(eos)
                buffer.extend(ids)
                pos.extend(range(len(ids)))
            n_full = len(buffer) // L
            for i in range(n_full):
                s = slice(i * L, (i+1) * L)
                p = torch.tensor(pos[s], dtype=torch.long)
                start = pos[i*L]
                if start != 0:
                    resets = (p[1:] == 0).nonzero()
                    end = resets[0].item() + 1 if len(resets) else L
                    p[:end] -= start
                yield {"input_ids": torch.tensor(buffer[s], dtype=torch.long), "position_ids": p, "shard": shard, "frag": frag}
            buffer, pos = buffer[n_full*L:], pos[n_full*L:]

class Collator:
    def __init__(self, tokenizer, column="text"):
        self.tokenizer = tokenizer
        self.column = column
    
    def __call__(self, rows):
        enc = self.tokenizer(
            [r[self.column] for r in rows],
            return_tensors = "pt",
            padding=True,
            truncation=True,
            max_length=8192
        )

        ids = enc["input_ids"]
        mask = enc["attention_mask"].bool()
        labels = ids.clone()
        labels.masked_fill_(~mask, -100)

        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels
            }

def packed_collate(items):
    ids = torch.cat([x["input_ids"] for x in items]).unsqueeze(0)
    pos = torch.cat([x["position_ids"] for x in items]).unsqueeze(0)

    starts = (pos[0] == 0).nonzero().flatten()
    cu = torch.cat([starts, torch.tensor([pos.shape[1]])]).to(torch.int32)
    max_len = int(cu.diff().max())
    max_len = 1 << (max_len-1).bit_length() # round up to power of 2, make the kernel compile friendly

    return {
        "input_ids": ids,
        "labels": ids,
        "position_ids": pos,
        "cu_seq_lens_q": cu,
        "cu_seq_lens_k": cu,
        "max_length_q": max_len,
        "max_length_k": max_len,
        "data_pos": (items[-1]["shard"], items[-1]["frag"]) # supply the information to training loop for saving data progress when creating checkpoints
    }

def load_dataset(uri: str, rank: int, world_size: int, split: str="train", workers: int=8, batch_size=4, seq_len=8192, skip: dict[int, int] = None,
                num_eval_fragment=2, eval_rows=2048, version=1, shuffle=True, block_rows=0, reverse=False, seed=0) -> DataLoader:
    s3.get_process(read_only=True)

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    loader: DataLoader = None

    # list evaluation set in memory prevent loading it every time
    if split == "eval":
        ds = SequentialLanceDataset(
                uri,
                rank=0,
                world_size=1,
                split="eval",
                num_eval_fragment=num_eval_fragment,
                eval_rows=eval_rows,
                version=version,
                shuffle=shuffle,
                reverse=reverse,
                seed=seed,
            )
        rows = list(ds)
        sampler = DistributedSampler(rows, num_replicas=world_size, rank=rank, shuffle=False)

        return DataLoader(
            dataset=rows,
            batch_size=batch_size,
            num_workers=workers,
            persistent_workers=True,
            sampler=sampler,
            pin_memory=True,
            collate_fn=Collator(tokenizer)
        )

    else:
        base = SequentialLanceDataset(
                uri,
                rank=rank,
                world_size=world_size,
                split="train",
                skip=skip,
                num_eval_fragment=num_eval_fragment,
                eval_rows=eval_rows,
                version=version,
                shuffle=shuffle,
                block_rows=block_rows,
                reverse=reverse,
                seed=seed,
            )

        ds = PackedDataset(base, tokenizer, seq_len)

        loader = DataLoader(
            dataset=ds,
            batch_size=batch_size,
            num_workers=workers,
            multiprocessing_context="spawn",
            persistent_workers=True,
            pin_memory=True,
            collate_fn=packed_collate
        )

    return loader