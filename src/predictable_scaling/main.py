import os
import torch
import wandb
import time
import datetime
import traceback
import argparse
import sys
import logging
import torch.distributed as dist

from dataclasses import dataclass
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer

from predictable_scaling.optimizer import muon, soap, soap_muon, muon_from_specs, soap_muon_from_specs
from predictable_scaling.hparams import load_hp_config, resolve_groups, resolve_soap, describe
from predictable_scaling.dataloader import load_dataset
from predictable_scaling.model import build_model, save_model, predefined_scales
from predictable_scaling.train import train, LogConfig, BranchConfig, CkptConfig
from predictable_scaling.scheduler import TokenLRScheduler, cosine_shape, wsd_shape, power_cool_shape, inv_sqrt_after
from predictable_scaling.checkpoint import load_model_weights, load_train_state
from predictable_scaling.eval import PalomaEval, SuiteEval

@dataclass(frozen=True)
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0

def setup_distributed() -> DistInfo:
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    return DistInfo(
        rank = dist.get_rank(),
        world_size = dist.get_world_size(),
        local_rank = local_rank,
        device = torch.device("cuda", local_rank)
    )

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max-tokens", type=float, default=30e9)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--name", type=str, default="training")
    p.add_argument("--tags", type=str, default="") # tag is comma seperated
    p.add_argument("--batch-size", type=int, default=4) # number of sequence per device per batch
    p.add_argument("--opt", type=str, default="muon")
    p.add_argument("--soap_lr", type=float, default=3e-3)
    p.add_argument("--lr-scheduler", type=str, default="wsd") # "wsd", "cosine", "powercool"
    p.add_argument("--lr-min-ratio", type=float, default=0.1)
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--powercool-exp", type=float, default=1.2) # exponent for powercool schedule, only needed if lr scheduler is power cool
    p.add_argument("--muon_lr", type=float, default=2.5e-3)
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--adam_lr", type=float, default=1.2e-3)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--rowgain-match", type=str, default=None, help="regex on parameter names; matching Muon params use row-gain (e.g. 'mlp\\.' or '.')")
    p.add_argument("--rowgain-a", type=float, default=0.02)
    p.add_argument("--rowgain-beta1", type=float, default=0.99)
    p.add_argument("--rowgain-beta2", type=float, default=0.99)
    p.add_argument("--rowgain-start", type=int, default=0) # optimizer steps before row-gain kicks in
    p.add_argument("--scale", type=str, default="150M")
    p.add_argument("--save-dir", type=str, default="models")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--save-token-embed-norm", action="store_true")
    p.add_argument("--z-loss", type=float, default=0.0)
    p.add_argument("--qk-norm", action="store_true")

    # per-module hyperparameters (muon / soap-muon). when set, replaces the --adam_* / --muon_* / --wd flags
    p.add_argument("--hp-config", type=str, default="") # yaml, see hparams.py
    p.add_argument("--hp", action="append", default=[]) # repeatable dotted override, e.g. --hp groups.embed.lr=3e-3
    p.add_argument("--untie-embedding", action="store_true")
    p.add_argument("--fixnorm-step", type=int, default=None)
    p.add_argument("--embed-lr-earlydecay", action="store_true")

    # bump investigation (see rowdecay.py)
    p.add_argument("--stop-tokens", type=float, default=0) # stop early; the LR schedule still follows --max-tokens
    p.add_argument("--row-counts", type=str, default="") # np int array of per-token counts, defines never-seen / seen rows
    p.add_argument("--row-decay", type=float, default=0.0) # embedding decay applied outside the optimizer (needs groups.embed.wd=0)
    p.add_argument("--row-decay-rows", type=str, default="all", choices=["all", "never", "seen"])
    p.add_argument("--row-decay-coupled", action="store_true") # L2 added to the gradient instead of decoupled decay
    p.add_argument("--opt-stats-every", type=int, default=0) # dense optimizer-state logging to <save_dir>/opt_stats.jsonl

    # checkpoint and branch
    p.add_argument("--ckpt-at", type=str, default="") # comma seperated value. save checkpoint at token count
    p.add_argument("--branch-from", type=str, default="") # the checkpoint you want to branch from
    p.add_argument("--trace-every", type=int, default=0)      # dense trajectory trace to <save_dir>/trace
    p.add_argument("--trace-params", type=str, default="")    # comma separated regexes on parameter names
    p.add_argument("--trace-state", type=str, default="exp_avg,momentum_buffer")  # optimizer state keys to save
    p.add_argument("--trace-row-params", type=str, default="") # regex: these params are saved at sampled rows only
    p.add_argument("--trace-rows", type=str, default="")      # e.g. never:2000,mid:2000,frequent:1000 (needs --row-counts)

    # dataset
    p.add_argument("--dataset", type=str, default="s3://flock-datasets/-projects/28/ben-kyle/dolma3_mix_150B_train")
    p.add_argument("--dataset-version", type=int, default=3)
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--block-rows", type=int, default=16,
                   help="global block shuffle: cut fragments into blocks of this many rows and permute all blocks; 0 = per-fragment streaming")
    p.add_argument("--data-reverse", action="store_true")
    p.add_argument("--data-seed", type=int, default=0)

    return p.parse_args()

def main():
    dist_info = setup_distributed()
    args = get_args()
    seq_len = 8192
    max_tokens = int(args.max_tokens)
    save_dir = f"{args.save_dir}/{args.name}"

    try:
        src = args.branch_from if args.branch_from != "" else None
        
        model = build_model(scale=args.scale, tie_embedding=not args.untie_embedding, z_loss=args.z_loss, qk_norm=args.qk_norm).to(dist_info.device)
        if src:
            load_model_weights(src, model, dist_info.device)

        # prepare for MFU calculation
        cfg = predefined_scales[args.scale]
        flops_per_token = cfg.flops_per_token(seq_len)
        peak_flops = 989e12 * dist_info.world_size  # H200 bf16 dense

        torch._dynamo.config.ignore_logging_functions.add(logging.Logger.warning_once)
        # raise the recompile limit, since the default 8 is less than the layers required by llama
        torch._dynamo.config.recompile_limit = 64
        torch._dynamo.config.accumulated_recompile_limit = 512
        for layer in model.model.layers:
            layer.compile()
        
        model = DistributedDataParallel(model, device_ids=[dist_info.local_rank])

        # Build Paloma scoring
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
        def build_evals():
            return (PalomaEval(model.module, tokenizer, dist_info),
                    PalomaEval(model.module, tokenizer, dist_info, docs_per_source=256),
                    SuiteEval(model.module, tokenizer, dist_info),
                    SuiteEval(model.module, tokenizer, dist_info, docs_per_task=100))

        if dist_info.is_main:   # main downloads/caches datasets first
            paloma_eval_full, paloma_eval_small, suite_eval_full, suite_eval_small = build_evals()
        dist.barrier()
        if not dist_info.is_main:
            paloma_eval_full, paloma_eval_small, suite_eval_full, suite_eval_small = build_evals()

        def eval_small():
            return {**paloma_eval_small(), **suite_eval_small()}

        hp_specs = None
        rowgain = None
        if args.rowgain_match is not None:
            if args.opt != "muon":
                raise ValueError("--rowgain-match needs --opt muon")
            rowgain = {"match": args.rowgain_match,
                       "opts": {"rg_a": args.rowgain_a, "rg_beta1": args.rowgain_beta1,
                                "rg_beta2": args.rowgain_beta2, "rg_start": args.rowgain_start}}
        if args.hp_config:
            if args.opt not in ("muon", "soap-muon"):
                raise ValueError("--hp-config is only supported with --opt muon or soap-muon")
            hp_cfg = load_hp_config(args.hp_config, args.hp)
            hp_specs = resolve_groups(hp_cfg, model.module)
            soap_hp = resolve_soap(hp_cfg) if args.opt == "soap-muon" else {}
            if args.opt == "soap-muon":
                opt = soap_muon_from_specs(model, hp_specs, soap_hp)
            else:
                opt = muon_from_specs(model, hp_specs, rowgain=rowgain)
            if dist_info.is_main:
                for name, hp in describe(hp_specs).items():
                    print(f"hp group {name}: {hp}")
        elif args.hp:
            raise ValueError("--hp needs --hp-config")
        elif args.opt == "muon":
            opt = muon(model, adam_lr=args.adam_lr, adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2, muon_lr=args.muon_lr, muon_momentum=args.muon_momentum, wd=args.wd, adam_eps=args.adam_eps, rowgain=rowgain)
        elif args.opt == "soap":
            opt = soap(model, lr=args.soap_lr)
        elif args.opt == "soap-muon":
            opt = soap_muon(model, shampoo_beta=0.95, adam_lr=args.adam_lr, adam_beta1=args.adam_beta1, adam_beta2=args.adam_beta2, muon_lr=args.muon_lr, muon_momentum=args.muon_momentum, wd=args.wd)
        else:
            raise ValueError(f"Unknown optimizer {args.opt}")

        if args.opt == "muon" and dist_info.is_main:
            print([(g["name"], g["algorithm"], len(g["params"])) for g in opt.param_groups])
        
        row_decay, opt_stats = None, None
        if args.row_decay or args.opt_stats_every:
            if not args.row_counts:
                raise ValueError("--row-decay / --opt-stats-every need --row-counts")
            from predictable_scaling.rowdecay import RowDecay, OptStats
            if args.row_decay:
                row_decay = RowDecay(model, opt, args.row_decay, args.row_decay_rows, args.row_counts,
                                     args.row_decay_coupled, dist_info.device)

        start_state, skip, progress = None, None, None
        if src:
            start_state, progress = load_train_state(src, opt, dist_info, model)
            skip = {shard: frag + 1 for shard, frag in progress.items()}
        if args.opt_stats_every and dist_info.is_main:   # after loading, so gain dims come from the start weights
            opt_stats = OptStats(model, opt, args.row_counts, save_dir, args.opt_stats_every, dist_info.device)

        trace = None
        if args.trace_every:
            from predictable_scaling.trace import Trace, sample_rows
            rows = None
            if args.trace_row_params:
                if not (args.row_counts and args.trace_rows):
                    raise ValueError("--trace-row-params needs --row-counts and --trace-rows")
                rows = sample_rows(args.row_counts, args.trace_rows)
            trace = Trace(model, opt, save_dir, args.trace_every, dist_info.rank,
                          params=args.trace_params.split(","), state_keys=args.trace_state.split(","),
                          row_params=args.trace_row_params or None, rows=rows)
            
        train_loader = load_dataset(args.dataset, dist_info.rank, dist_info.world_size, split="train", 
                                    batch_size=args.batch_size, seq_len=seq_len, skip=skip, version=args.dataset_version,
                                    workers=4, shuffle=not args.no_shuffle, block_rows=args.block_rows,
                                    num_eval_fragment=0 if args.no_shuffle else 2,
                                    reverse=args.data_reverse, seed=args.data_seed)
        
        eval_loader = None
        if not args.no_shuffle:   # with --no-shuffle nothing is held out
            eval_loader = load_dataset(args.dataset, dist_info.rank, dist_info.world_size, split="eval",
                                       batch_size=args.batch_size, seq_len=seq_len, version=args.dataset_version,
                                       workers=2, shuffle=True, seed=args.data_seed)   # same seed → exactly the fragments this run never trains on

        if args.lr_scheduler == "wsd":
            shape = wsd_shape(decay_frac=args.decay_frac, min_ratio=args.lr_min_ratio)
        elif args.lr_scheduler == "cosine":
            shape = cosine_shape(min_ratio=args.lr_min_ratio)
        elif args.lr_scheduler == "powercool":
            shape = power_cool_shape(decay_frac=args.decay_frac, power=args.powercool_exp, min_ratio=args.lr_min_ratio)
        
        shapes = {}
        if args.embed_lr_earlydecay:
            token_per_step=dist_info.world_size * (args.batch_size * seq_len - 1)
            shapes = {"embed": inv_sqrt_after(shape, args.fixnorm_step * token_per_step / args.max_tokens)}
        scheduler = TokenLRScheduler(opt, args.max_tokens, default_shape=shape, param_shapes=shapes)

        run_config = {
            **vars(args)
        }
        if hp_specs is not None:
            run_config["hp"] = describe(hp_specs) # resolved values, filterable as hp.<group>.<key>
            if soap_hp:
                run_config["hp"]["soap"] = soap_hp
            for k in ("adam_lr", "adam_beta1", "adam_beta2", "adam_eps", "muon_lr", "muon_momentum", "wd"):
                run_config.pop(k) # unused with --hp-config; drop so they can't be mistaken for real values

        branch_config = None
        if src:
            branch_config = BranchConfig(
                start_state=start_state,
                start_progress=progress
            )

        ckpt_config = None
        if args.ckpt_at != "":
            ckpt_at = sorted(int(float(x)) for x in args.ckpt_at.split(","))
            ckpt_config = CkptConfig(ckpt_at=ckpt_at, save_dir=save_dir)

        train(
            model=model,
            opt=opt, 
            train_loader=train_loader, 
            eval_loader=eval_loader,
            scheduler=scheduler,
            dist_info=dist_info, 
            max_tokens=max_tokens, 
            token_per_step=dist_info.world_size * (args.batch_size * seq_len - 1),
            
            log_config=LogConfig(
                name=args.name, 
                log_every=args.log_every,
                tags=args.tags.split(","), 
                eval_every=args.eval_every, 
                config=run_config,
                profile=args.profile,
                token_embed_norm=args.save_token_embed_norm,
                metrics_dir=save_dir
                ),
            eval_score_fn=eval_small,
            branch_config=branch_config,
            ckpt_config=ckpt_config,
            flops_per_token=flops_per_token,
            fixnorm_step=args.fixnorm_step,
            peak_flops=peak_flops,
            stop_tokens=int(args.stop_tokens) if args.stop_tokens else None,
            row_decay=row_decay,
            opt_stats=opt_stats,
            trace=trace,
        )
        if trace is not None:
            trace.flush()
            
        dist.barrier()
        if dist_info.is_main:
            save_model(model, save_dir)
        dist.barrier()

        # paloma eval
        eval_start = time.perf_counter()
        scores = suite_eval_full()
        eval_end = time.perf_counter()
        if dist_info.is_main:
            wandb.log(scores)
            wandb.log({"eval/suite_eval_seconds": eval_end - eval_start})
            for k, v in scores.items():
                wandb.summary[k.removeprefix("eval/")] = v   # e.g. summary["suites/mmlu"]

    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()