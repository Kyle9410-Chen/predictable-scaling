"""Row-masked embedding weight decay and dense optimizer-state logging (bump investigation).

RowDecay: weight decay on a subset of embedding rows, applied outside the optimizer.
  Set the embed group's own wd to 0 (--hp groups.embed.wd=0) so decay is not applied twice.
  decoupled (default): after opt.step(), w <- w * (1 - lr_embed * wd) on the chosen rows (= AdamW decay).
  coupled:             before opt.step(), grad += wd * w on the chosen rows (L2 through Adam's m and v).

OptStats: every `every` steps, on rank 0, compares this step's gradient with Adam's state *before*
  the step (v_{t-1}), for never-seen / frequent embedding rows and for the layer-0 input-gain dims
  that never-seen rows load on. Appends one JSON line per logged step to <metrics_dir>/opt_stats.jsonl.
"""
from __future__ import annotations
import json
import os
import numpy as np
import torch


def _embed_group(opt):
    for g in opt.param_groups:
        if g.get("name") == "embed":
            return g
    raise ValueError("no optimizer group named 'embed'")


def row_masks(counts_path: str, device) -> dict[str, torch.Tensor]:
    """Token-count file (np.save'd int array, one count per vocab id) -> boolean row masks."""
    c = np.load(counts_path)
    return {"never": torch.tensor(c == 0, device=device),
            "seen": torch.tensor(c >= 1, device=device),
            "frequent": torch.tensor(c >= 1000, device=device),
            "all": torch.ones(len(c), dtype=torch.bool, device=device)}


class RowDecay:
    def __init__(self, model, opt, wd: float, rows: str, counts_path: str, coupled: bool, device):
        self.E = model.module.model.embed_tokens.weight
        self.group = _embed_group(opt)
        if self.group["wd"] != 0:
            raise ValueError("RowDecay: set the embed group's wd to 0 (--hp groups.embed.wd=0)")
        mask = row_masks(counts_path, device)[rows]
        if mask.numel() != self.E.shape[0]:
            raise ValueError(f"mask has {mask.numel()} rows, embedding has {self.E.shape[0]}")
        self.col = mask.to(self.E.dtype).unsqueeze(1)   # (vocab, 1)
        self.wd, self.coupled = wd, coupled

    @torch.no_grad()
    def before_step(self):
        if self.coupled and self.E.grad is not None:
            self.E.grad.add_(self.E.detach() * self.col, alpha=self.wd)

    @torch.no_grad()
    def after_step(self):
        if not self.coupled:
            self.E.mul_(1 - self.group["lr"] * self.wd * self.col)


class OptStats:
    def __init__(self, model, opt, counts_path: str, out_dir: str, every: int, device):
        m = model.module
        self.E = m.model.embed_tokens.weight
        self.G = m.model.layers[0].input_layernorm.weight
        self.opt, self.every = opt, every
        self.eg = _embed_group(opt)
        self.gg = next(g for g in opt.param_groups if any(p is self.G for p in g["params"]))
        masks = row_masks(counts_path, device)
        self.rows = {"never": masks["never"], "frequent": masks["frequent"]}
        with torch.no_grad():   # the 16 gain dims never-seen rows load on most (as in the analysis)
            X = self.E.detach().float()[self.rows["never"]]
            Xh = X / X.pow(2).mean(1, keepdim=True).sqrt()
            k = Xh.pow(2).mean(0).topk(16).indices
        self.dims = {"g16": torch.zeros(self.G.numel(), dtype=torch.bool, device=device)}
        self.dims["g16"][k] = True
        self.dims["grest"] = ~self.dims["g16"]
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "opt_stats.jsonl")
        with open(os.path.join(out_dir, "opt_stats_dims.json"), "w") as f:
            json.dump(sorted(k.tolist()), f)
        self._pre = None

    def _state(self, p, group):
        s = self.opt.state.get(p, {})
        if "exp_avg_sq" not in s:
            return None
        t = float(s["step"])
        b1, b2 = group["betas"]
        return s["exp_avg"].float() / (1 - b1 ** t), s["exp_avg_sq"].float() / (1 - b2 ** t), group["eps"]

    @torch.no_grad()
    def _block(self, out, name, g, m, v, eps, mask, rowwise):
        """g: this step's grad; m, v: bias-corrected state before the step."""
        gm, vm, mm = g[mask], v[mask], m[mask]
        r = gm.pow(2) / (vm + eps ** 2)                      # g_t^2 / v_{t-1}: ~1 steady, >>1 a spike Adam hasn't seen
        rr = r.mean(1) if rowwise else r
        out[f"{name}/rms_g"] = gm.pow(2).mean().sqrt()
        out[f"{name}/rms_sv"] = vm.mean().sqrt()
        out[f"{name}/mismatch_mean"] = rr.mean()
        out[f"{name}/mismatch_max"] = rr.max()
        out[f"{name}/rms_u_prev"] = (mm / (vm.sqrt() + eps)).pow(2).mean().sqrt()
        if rowwise:
            gbar = gm.mean(0)
            out[f"{name}/coh_g"] = (gm / gm.norm(dim=1, keepdim=True).clamp_min(1e-30)).mean(0).norm()
            out[f"{name}/cos_gbar_mbar"] = torch.nn.functional.cosine_similarity(gbar, mm.mean(0), 0)

    @torch.no_grad()
    def before_step(self, step: int):
        self._pre = None
        if step % self.every or self.E.grad is None:
            return
        out = {}
        se = self._state(self.E, self.eg)
        if se is not None:
            m, v, eps = se
            g = self.E.grad.float()
            for n, mask in self.rows.items():
                self._block(out, f"embed/{n}", g, m, v, eps, mask, True)
        sg = self._state(self.G, self.gg)
        if sg is not None and self.G.grad is not None:
            m, v, eps = sg
            for n, mask in self.dims.items():
                self._block(out, f"gain0/{n}", self.G.grad.float(), m, v, eps, mask, False)
        self._pre = out

    @torch.no_grad()
    def after_step(self, step: int, tokens_seen: int):
        if self._pre is None:
            return
        out = self._pre
        E = self.E.detach().float()
        for n, mask in self.rows.items():
            out[f"embed/{n}/wnorm_mean"] = E[mask].norm(dim=1).mean()
        G = self.G.detach().float()
        for n, mask in self.dims.items():
            out[f"gain0/{n}/w_mean"] = G[mask].mean()
        keys = list(out)
        vals = torch.stack([torch.as_tensor(out[k], dtype=torch.float32, device=E.device) for k in keys]).tolist()
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": step, "tokens": tokens_seen, "lr_embed": float(self.eg["lr"]),
                                **dict(zip(keys, vals))}) + "\n")
        self._pre = None
