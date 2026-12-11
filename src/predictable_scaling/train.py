from __future__ import annotations
import os
from pathlib import Path 
from typing import TYPE_CHECKING
import torch
import wandb
import time
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import numpy as np
from predictable_scaling.scheduler import TokenLRScheduler
from predictable_scaling.eval import eval
from predictable_scaling.checkpoint import save_checkpoint, prune_checkpoints
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from contextlib import nullcontext

if TYPE_CHECKING:
    from predictable_scaling.main import DistInfo

class LogConfig:
    def __init__(self, name, log_every: int=10,eval_every: int=100, tags: list[str]=["baseline"], config: dict=None, profile=False, token_embed_norm=False, metrics_dir=""):
        self.project = "lab8"
        self.name = name
        self.log_every = log_every
        self.eval_every = eval_every
        self.tags = tags
        self.config = config
        self.profile = profile
        self.token_embed_norm = token_embed_norm
        self.metrics_dir = metrics_dir

        if token_embed_norm and metrics_dir == "":
            raise ValueError("metrics_dir must be set if token_embed_norm is True")

class CkptConfig:
    def __init__(self, ckpt_every:int = 0, keep_last: int =2, ckpt_at: tuple[int, ...]=(), save_dir: str=""):
        self.ckpt_every = ckpt_every
        self.keep_last = keep_last
        self.ckpt_at = ckpt_at
        self.save_dir = save_dir

class BranchConfig:
    def __init__(self, start_state: dict=None, start_progress: dict=None):
        self.start_state = start_state
        self.start_progress = start_progress

def _t():
    torch.cuda.synchronize()
    return time.perf_counter()

@torch.no_grad()
def effective_rank(W: torch.Tensor) -> float:
    """Roy & Vetterli (2007) effective rank, normalized to [0, 1] by min(v, d)
    (Kulkarni et al. 2026, arXiv 2602.20433, Eq. 1): p_k = s_k / sum(s)."""
    s = torch.linalg.svdvals(W.float())
    p = s / s.sum()
    return (torch.exp(-(p * torch.log(p + 1e-12)).sum()) / min(W.shape)).item()

def train(
        model: DistributedDataParallel, 
        opt,
        train_loader: torch.utils.data.DataLoader,
        scheduler: TokenLRScheduler,
        dist_info: DistInfo, 
        token_per_step: int,
        max_tokens: int,
        flops_per_token: float, # for MFU calculation
        peak_flops: float, # for MFU calculation
        eval_loader: torch.utils.data.DataLoader = None,
        eval_score_fn=None, # a function that take no input and return evaluation score of the model
        log_config: LogConfig=None,
        ckpt_config: CkptConfig=None,
        branch_config: BranchConfig=None,
    ):
    
    start_state = branch_config.start_state if branch_config else {}

    if dist_info.is_main:
        wandb.init(
            project=log_config.project,
            name=log_config.name,
            tags=log_config.tags,
            config=log_config.config,
            )
        if log_config.token_embed_norm and log_config.metrics_dir:
            for sub in ("token_embed_norm", "token_eff_unembed_norm", "final_norm_gain"):
                os.makedirs(Path(log_config.metrics_dir) / sub, exist_ok=True)

    # see how knowledge base moves
    kb = getattr(getattr(model, "module", model).model, "kb", None)
    E0 = kb.weight.detach().clone() if kb is not None else None

    model.train()

    # start from resume state if any
    step0 = start_state.get("step", 0)
    tokens_seen = start_state.get("tokens_seen", 0)

    # critical batch size logging
    ema_g2 = start_state.get("ema_g2")
    ema_trS = start_state.get("ema_trS")
    
    last_time = time.perf_counter()
    last_token = tokens_seen

    progress: dict[int, int] = dict(branch_config.start_progress) if branch_config else {}
    if ckpt_config is not None and ckpt_config.ckpt_every > 0:
        next_roll = (tokens_seen // ckpt_config.ckpt_every + 1) * ckpt_config.ckpt_every
    else:
        next_roll = None
    pending_at = [t for t in ckpt_config.ckpt_at if t > tokens_seen] if ckpt_config else []

    if log_config.profile:
        from collections import defaultdict
        timing = defaultdict(float)
        n_timed = 0
        t_end = _t()

    for step, batch in enumerate(train_loader, start=step0 + 1):
        if log_config.profile:
            t_data = _t()

        # update progress for this shard
        shard, frag = batch.pop("data_pos")
        progress[shard] = frag

        batch = {k: v.to(dist_info.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        torch._dynamo.mark_dynamic(batch["cu_seq_lens_q"], 0) # it change every batch. tell torch compile it is dynamic
        torch._dynamo.mark_dynamic(batch["cu_seq_lens_k"], 0)

        measure = step % log_config.log_every == 0

        opt.zero_grad()

        if log_config.profile:
            t0 = _t()

        # we need to take the batch loss in different device. so use no_sync
        with (model.no_sync() if measure else nullcontext()):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            if log_config.profile:
                t1 = _t()
            loss.backward()

        if log_config.profile:
            t2 = _t()

        # log grad norm and critical batchsize
        if measure:
            grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
            flat = _flatten_dense_tensors(grads)

            # McCandlish et al. 2018, An Empirical Model of Large-Batch Training.
            # |G_small|^2, averaged over ranks (each rank is one small-batch sample)
            small_batch_grad_square = flat.float().pow(2).sum()
            dist.all_reduce(small_batch_grad_square, op=dist.ReduceOp.AVG)

            # Sync the overall grad with all ranks
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
                g.copy_(synced)
            big_batch_grad_square = flat.float().pow(2).sum()

            # get the batch size in tokens
            B_small: float = token_per_step / dist_info.world_size
            B_big: float = token_per_step

            # calculate gradient square and noise
            g2 = (B_big * big_batch_grad_square - B_small * small_batch_grad_square) / (B_big - B_small)
            trS = (small_batch_grad_square - big_batch_grad_square) / (1/B_small - 1/B_big)

            # average the noise estimator over time (EMA)
            ema_g2 = g2.item() if ema_g2 is None else 0.95 * ema_g2 + 0.05 * g2.item()
            ema_trS = trS.item() if ema_trS is None else 0.95 * ema_trS + 0.05 * trS.item()

            # critical batch size
            B_critical_tokens_raw = trS / g2
            B_critical_tokens = ema_trS / ema_g2

            total_norm = big_batch_grad_square.sqrt()

            if dist_info.is_main:
                wandb.log(
                    {
                        "train/grad_norm": total_norm.item(),
                        "train/B_critical_tokens_ema": B_critical_tokens,
                        "train/B_critical_tokens_raw": B_critical_tokens_raw
                    }, step=step)

        if log_config.profile:
            t3 = _t()

        scheduler.update(tokens_seen)
        opt.step()

        if log_config.profile:
            t4 = _t()

        if log_config.profile:
            if step > 50 and not measure:
                timing["data"] += t_data - t_end
                timing["h2d"]  += t0 - t_data
                timing["fwd"]  += t1 - t0
                timing["bwd"]  += t2 - t1
                timing["opt"]  += t4 - t3
                n_timed += 1
            if measure and step > 50:
                timing["cbs"] += t3 - t2          # cost of one CBS measurement
                timing["n_cbs"] += 1

            if dist_info.is_main and n_timed and step % 50 == 0:
                ms = {k: 1e3 * v / n_timed for k, v in timing.items() if k not in ("cbs", "n_cbs")}
                cbs = 1e3 * timing["cbs"] / max(timing["n_cbs"], 1)
                print("timing ms/step: " + "  ".join(f"{k}={v:.1f}" for k, v in ms.items())
                    + f"  | cbs_block={cbs:.1f}ms each")


        tokens_seen += token_per_step

        # save checkpoint
        keep = bool(pending_at) and tokens_seen >= pending_at[0]
        roll = next_roll is not None and next_roll <= tokens_seen
        if keep or roll:
            path=f"{ckpt_config.save_dir}/tok_{tokens_seen}"
            save_checkpoint(path, model, opt, 
                            {"step": step, "tokens_seen": tokens_seen, "ema_g2": ema_g2, "ema_trS": ema_trS,
                             "wandb_id": wandb.run.id if dist_info.is_main else None},
                             progress, dist_info)
            if dist_info.is_main:
                if keep:
                    open(f"{path}/KEEP", "w").close()
                prune_checkpoints(ckpt_config.save_dir, ckpt_config.keep_last)
            dist.barrier() # every rank complete saving
            while pending_at and tokens_seen >= pending_at[0]:
                pending_at.pop(0)
            if next_roll is not None:
                next_roll = (tokens_seen // ckpt_config.ckpt_every + 1) * ckpt_config.ckpt_every if ckpt_config.ckpt_every else None
            last_time = time.perf_counter() # keep save time out of tokens/sec


        # log loss, token_seen, lr
        if measure:
            avg_loss = loss.detach().clone()
            max_loss = loss.detach().clone()
            dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
            dist.all_reduce(max_loss, op=dist.ReduceOp.MAX)

            now = time.perf_counter()
            tokens_per_sec = (tokens_seen - last_token) / (now - last_time)
            last_time, last_token = time.perf_counter(), tokens_seen
            mfu = flops_per_token * tokens_per_sec / peak_flops

            if dist_info.is_main:
                wandb.log(
                    {
                        "train/loss": avg_loss.item(), 
                        "train/loss_max": max_loss.item(), 
                        "train/lr_ratio": scheduler.ratio,
                        # by group name; a muon group this rank owns no matrix of is absent here
                        # (its lr is still base * lr_ratio)
                        **{f"train/lr_{g.get('name', i)}": float(g["lr"]) for i, g in enumerate(opt.param_groups)},
                        "train/total_tokens": tokens_seen,
                        "train/tokens_per_second": tokens_per_sec,
                        "train/mfu": mfu
                    }, 
                    step=step
                )
                print(f"step={step} tokens={tokens_seen:,} loss={avg_loss.item():.4f} loss_max={max_loss.item():.4f}")

            # PKM: how much of E the retrieval actually uses since the last log (rank 0's tokens)
            pkm = [l.mlp for l in getattr(model, "module", model).model.layers if hasattr(l.mlp, "usage")]
            if pkm:
                if dist_info.is_main:
                    stats = {}
                    for i, b in enumerate(pkm):
                        u = b.usage.double()
                        p = u / u.sum().clamp_min(1e-12)
                        ent = -(p * p.clamp_min(1e-30).log()).sum()
                        stats[f"pkm/rows_hit_frac/L{i}"] = (u > 0).double().mean().item()
                        stats[f"pkm/eff_rows_frac/L{i}"] = (ent.exp() / u.numel()).item()  # exp(entropy) / N
                    hit = torch.stack([b.usage > 0 for b in pkm]).any(0)                    # E is shared
                    stats["pkm/rows_hit_frac/any_layer"] = hit.double().mean().item()
                    wandb.log(stats, step=step)
                for b in pkm:
                    b.usage.zero_()

        # evaluation
        if eval_loader is not None and step % log_config.eval_every == 0:
            eval_start = time.perf_counter()
            eval_loss = eval(model, eval_loader, dist_info)
            eval_end = time.perf_counter()
            last_time = last_time + (eval_end - eval_start) # leave the eval time out of tokens/sec calculation
            if dist_info.is_main:
                wandb.log(
                    {
                        "eval/loss": eval_loss,
                        "eval/perplexity": torch.exp(torch.tensor(eval_loss)),
                        "eval/seconds": eval_end - eval_start
                    },
                    step=step
                )

        if eval_score_fn is not None and step % log_config.eval_every == 0:
            eval_start = time.perf_counter()
            scores = eval_score_fn()
            eval_end = time.perf_counter()
            last_time = last_time + (eval_end - eval_start) # leave the eval time out of tokens/sec calculation
            if dist_info.is_main:
                wandb.log(scores, step=step)
                wandb.log({"eval/suite_eval_seconds": eval_end - eval_start}, step=step) # the score function is paloma in our case

        if dist_info.is_main and step % log_config.eval_every == 0:
            if E0 is not None:
                E = kb.weight.detach()
                cos = torch.nn.functional.cosine_similarity(E, E0, dim=1)
                wandb.log({
                    "kb/cos_to_init_mean": cos.mean().item(),
                    "kb/row_rms": E.pow(2).mean(1).sqrt().mean().item()
                })
            m = model.module
            W = m.lm_head.weight
            g = m.model.norm.weight
            with torch.no_grad():
                Wf, gf = W.detach().float(), g.detach().float()
                row_norms = Wf.norm(dim=1)              # (vocab,)  ||w_i||
                eff_row_norms = (Wf * gf).norm(dim=1)   # (vocab,)  ||g ⊙ w_i||, the logit scale per token
            if log_config.token_embed_norm:
                d = log_config.metrics_dir
                np.save(os.path.join(d, "token_embed_norm",   f"step_{step:07d}.npy"), row_norms.cpu().numpy())
                np.save(os.path.join(d, "token_eff_unembed_norm", f"step_{step:07d}.npy"), eff_row_norms.cpu().numpy())
                np.save(os.path.join(d, "final_norm_gain",    f"step_{step:07d}.npy"), gf.cpu().numpy())  # (hidden,)
            q = torch.tensor([0.1, 0.5, 0.9], device=gf.device)
            gq = gf.quantile(q)
            eq = eff_row_norms.quantile(q)
            wandb.log({
                "train/erank_unembed": effective_rank(W),
                "train/erank_unembed_effective": effective_rank(W * g),
                "train/embed_l2_norm": row_norms.norm().item(),
                # final-norm gain g
                "train/final_norm_gain/mean": gf.mean().item(),
                "train/final_norm_gain/abs_mean": gf.abs().mean().item(),
                "train/final_norm_gain/l2_norm": gf.norm().item(),
                "train/final_norm_gain/median": gq[1].item(),
                "train/final_norm_gain/p10": gq[0].item(),
                "train/final_norm_gain/p90": gq[2].item(),
                # effective unembedding g ⊙ W
                "train/eff_unembed/l2_norm": eff_row_norms.norm().item(),   # = ||W*g||_F
                "train/eff_unembed/row_mean": eff_row_norms.mean().item(),
                "train/eff_unembed/row_median": eq[1].item(),
                "train/eff_unembed/row_p10": eq[0].item(),
                "train/eff_unembed/row_p90": eq[2].item(),
            }, step=step)

        if tokens_seen >= max_tokens:
            break

        if log_config.profile:
            t_end = _t()

    if dist_info.is_main:
        wandb.summary["oj_total_tokens"] = tokens_seen
        wandb.summary["total_tokens"] = tokens_seen