"""Dense trajectory trace for path-efficiency analysis (bump investigation).

Every `every` optimizer steps, right after opt.step() (grads are still set; zero_grad runs at the top of
the next step), saves for every parameter whose name matches one of `params` (regexes, re.search):
  weight and grad                     -> written by rank 0
  optimizer state in `state_keys`     -> written by the lowest rank that holds it (Muon shards its state
                                         by rank; replicated AdamW state is written once)
Parameters matching `row_params` are saved only at the rows in `rows` ({set name: row ids}); the ids are
concatenated in dict order and saved to trace/rows.pt.
Snapshots are kept on CPU and written every `flush` snapshots to <out_dir>/trace/r<rank>_<first step>.pt,
each {"<param name>/<w|grad|state key>": tensor stacked over snapshots, "step", "tokens"}. All fp32.
"""
import os
import re
import numpy as np
import torch
import torch.distributed as dist

ROW_SETS = {   # token count (fineweb-edu-dev sample) -> row set
    "never":    lambda c: c == 0,
    "mid":      lambda c: (c >= 1) & (c < 1000),
    "frequent": lambda c: c >= 1000,
}


def sample_rows(counts_path: str, spec: str, seed: int = 0) -> dict[str, np.ndarray]:
    """spec 'never:2000,mid:2000,frequent:1000' -> {set: sorted row ids}, a fixed sample per seed."""
    c, rng, out = np.load(counts_path), np.random.default_rng(seed), {}
    for item in spec.split(","):
        name, n = item.split(":")
        pool = np.flatnonzero(ROW_SETS[name](c))
        out[name] = np.sort(rng.choice(pool, min(int(n), len(pool)), replace=False))
    return out


class Trace:
    def __init__(self, model, opt, out_dir, every, rank, params: list[str], state_keys: list[str],
                 row_params: str | None = None, rows: dict[str, np.ndarray] | None = None, flush: int = 100):
        self.opt, self.every, self.rank, self.flush_n, self.state_keys = opt, every, rank, flush, state_keys
        self.dir = os.path.join(out_dir, "trace")
        os.makedirs(self.dir, exist_ok=True)
        named = {n.removeprefix("_orig_mod."): p for n, p in model.module.named_parameters()}
        self.params = {n: p for n, p in named.items() if any(re.search(r, n) for r in params)}
        if not self.params:
            raise ValueError(f"--trace-params matched no parameter: {params}")
        self.ids = {}
        if row_params:
            ids = torch.tensor(np.concatenate(list(rows.values())), device=next(iter(self.params.values())).device)
            self.ids = {n: ids for n in self.params if re.search(row_params, n)}
            if rank == 0:
                torch.save({k: torch.tensor(v) for k, v in rows.items()}, os.path.join(self.dir, "rows.pt"))
        self.own = None                                 # {param name: [state keys this rank writes]}
        self.buf, self.steps, self.tokens = {}, [], []

    def _resolve_owners(self):
        """Called once, on every rank at the same step (state exists only after the first opt.step)."""
        have = {n: [k for k in self.state_keys if k in self.opt.state.get(p, {})] for n, p in self.params.items()}
        world = dist.get_world_size() if dist.is_initialized() else 1
        allh = [have] if world == 1 else [None] * world
        if world > 1:
            dist.all_gather_object(allh, have)
        self.own, missing = {}, []
        for n in self.params:
            for k in self.state_keys:
                holders = [r for r, h in enumerate(allh) if k in h[n]]
                if not holders:
                    missing.append(f"{n}/{k}")
                elif holders[0] == self.rank:
                    self.own.setdefault(n, []).append(k)
        if self.rank == 0:
            for n, p in self.params.items():
                shape = (len(self.ids[n]),) + tuple(p.shape[1:]) if n in self.ids else tuple(p.shape)
                print(f"[trace] {n} {shape}", flush=True)
            if missing:   # expected for keys an optimizer doesn't use (e.g. momentum_buffer on an AdamW param)
                print(f"[trace] no rank holds: {missing}", flush=True)

    def _put(self, k, t):
        self.buf.setdefault(k, []).append(t.detach().float().cpu())

    @torch.no_grad()
    def after_step(self, step: int, tokens_seen: int):
        if step % self.every:
            return
        if self.own is None:
            self._resolve_owners()
        for n, p in self.params.items():
            sel = (lambda t: t[self.ids[n]]) if n in self.ids else (lambda t: t)
            if self.rank == 0:
                self._put(f"{n}/w", sel(p))
                if p.grad is not None:
                    self._put(f"{n}/grad", sel(p.grad))
            for k in self.own.get(n, []):
                self._put(f"{n}/{k}", sel(self.opt.state[p][k]))
        if self.buf:         # a rank that writes nothing keeps no step list
            self.steps.append(step)
            self.tokens.append(tokens_seen)
            if len(self.steps) >= self.flush_n:
                self.flush()

    def flush(self):
        if not self.steps:
            return
        out = {k: torch.stack(v) for k, v in self.buf.items()}
        out["step"], out["tokens"] = torch.tensor(self.steps), torch.tensor(self.tokens)
        torch.save(out, os.path.join(self.dir, f"r{self.rank}_{self.steps[0]:07d}.pt"))
        self.buf, self.steps, self.tokens = {}, [], []