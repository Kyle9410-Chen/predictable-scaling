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
    def __init__(self, name, log_every: int=10,eval_every: int=100, tags: list[str]=["baseline"], config: dict=None, profile=False, token_embed_norm=False, 
                 metrics_dir="", untie_embedding=False):
        self.project = "lab8"
        self.name = name
        self.log_every = log_every
        self.eval_every = eval_every
        self.tags = tags
        self.config = config
        self.profile = profile
        self.token_embed_norm = token_embed_norm
        self.untie_embedding = untie_embedding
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
        fixnorm_step: int=None,
        stop_tokens: int=None, # stop before max_tokens without changing the LR schedule
        row_decay=None,        # rowdecay.RowDecay
        opt_stats=None,        # rowdecay.OptStats (rank 0 only)
        trace=None,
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
            for sub in ("token_embed_norm", "token_eff_unembed_norm", "final_norm_gain", "svd_unembed", "svd_eff_unembed"):
                os.makedirs(Path(log_config.metrics_dir) / sub, exist_ok=True)
            
            if log_config.untie_embedding:
                for sub in ("embed_token_norm", "svd_embed_token"):
                    os.makedirs(Path(log_config.metrics_dir) / sub, exist_ok=True)
    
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

    # control embedding norm
    fixnorm_target = None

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
                out = model(**batch)
                loss = out.loss
            z_loss = getattr(out, "z_loss", None)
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
        if opt_stats is not None:
            opt_stats.before_step(step)   # this step's grad vs Adam's state before the step
        if row_decay is not None:
            row_decay.before_step()
        opt.step()
        if row_decay is not None:
            row_decay.after_step()
        if opt_stats is not None:
            opt_stats.after_step(step, tokens_seen + token_per_step)
        if trace is not None:
            trace.after_step(step, tokens_seen + token_per_step)
        if fixnorm_step is not None and step >= fixnorm_step:
            with torch.no_grad():
                E = model.module.model.embed_tokens.weight          # tied -> also lm_head
                if fixnorm_target is None:                        # capture each row's norm once
                    fixnorm_target = E.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                E.mul_((fixnorm_target / E.float().norm(dim=1, keepdim=True).clamp_min(1e-8)).to(E.dtype))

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

            if z_loss is not None:
                avg_z_loss = z_loss.detach().float().clone()
                dist.all_reduce(avg_z_loss, op=dist.ReduceOp.AVG)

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
                        "train/mfu": mfu,
                        **({"train/z_loss": avg_z_loss.item(),                     # z_coef * mean (log Z)^2, part of train/loss
                            "train/ce_loss": avg_loss.item() - avg_z_loss.item()}       # compare runs on this, not train/loss
                           if z_loss is not None else {}),
                    }, 
                    step=step
                )
                print(f"step={step} tokens={tokens_seen:,} loss={avg_loss.item():.4f} loss_max={max_loss.item():.4f}")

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
                s_W  = torch.linalg.svdvals(Wf)          # (768,)
                s_Wg = torch.linalg.svdvals(Wf * gf)
                np.save(os.path.join(d, "svd_unembed",     f"step_{step:07d}.npy"), s_W.cpu().numpy())
                np.save(os.path.join(d, "svd_eff_unembed", f"step_{step:07d}.npy"), s_Wg.cpu().numpy())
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

            if log_config.untie_embedding:
                W_embed_token = m.model.embed_tokens.weight
                Wf_embed = W_embed_token.detach().float()
                row_norms = Wf_embed.norm(dim=1)
                np.save(os.path.join(log_config.metrics_dir, "embed_token_norm", f"step_{step:07d}.npy"), row_norms.cpu().numpy())
                s_W_embed = torch.linalg.svdvals(Wf_embed)
                np.save(os.path.join(log_config.metrics_dir, "svd_embed_token", f"step_{step:07d}.npy"), s_W_embed.cpu().numpy())
                wandb.log({
                    "train/erank_embed_token": effective_rank(W_embed_token),
                    "train/embed_token_l2_norm": row_norms.norm().item()
                })

        if tokens_seen >= max_tokens or (stop_tokens is not None and tokens_seen >= stop_tokens):
            break

        if log_config.profile:
            t_end = _t()

    if dist_info.is_main:
        wandb.summary["oj_total_tokens"] = tokens_seen
        wandb.summary["total_tokens"] = tokens_seen