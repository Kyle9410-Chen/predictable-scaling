import math
from collections.abc import Callable
import torch

Shape = Callable[[float], float]

def cosine_shape(warmup_frac=0.0, min_ratio=0.0) -> Callable[[float], float]:
    def shape(p: float) -> float:
        if p < warmup_frac:
            return p / warmup_frac
        t = (p - warmup_frac) / (1 - warmup_frac)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    
    return shape

def wsd_shape(warmup_frac=0.01, decay_frac=0.2, min_ratio=0.0) -> Callable[[float], float]:
    decay_start = 1 - decay_frac

    def shape(p: float) -> float:
        if p < warmup_frac:
            return p / warmup_frac
        if decay_frac == 0 or p < decay_start:
            return 1.0
        return 1 - (1 - min_ratio) * (p - decay_start) / decay_frac
    
    return shape

def power_cool_shape(warmup_frac=0.01, decay_frac=0.2, power=1.2, min_ratio=0.0) -> Callable[[float], float]:
    decay_start = 1 - decay_frac

    def shape(p: float) -> float:
        if p < warmup_frac:
            return p / warmup_frac
        if decay_frac == 0 or p < decay_start:
            return 1.0
        
        t = (p - decay_start) / decay_frac
        return min_ratio + (1 - min_ratio) * ((1 - t) ** power)
    
    return shape

def inv_sqrt_after(base: Shape, start_frac: float) -> Shape:
    """base(p) until start_frac, then base(p) * sqrt(start_frac / p)."""
    return lambda p: base(p) if p < start_frac else base(p) * (start_frac / p) ** 0.5


class TokenLRScheduler:
    def __init__(self, opt, max_tokens: int, default_shape: Shape, param_shapes: dict[str, Shape] | None = None):
        self.opt = opt
        self.default = default_shape
        self.shapes = [(param_shapes or {}).get(g.get("name"), default_shape) for g in opt.param_groups]
        unknown = set(param_shapes or {}) - {g.get("name") for g in opt.param_groups}
        if unknown:
            raise ValueError(f"schedule given for unknown param groups: {sorted(unknown)}")

        self.max_tokens = max_tokens
        self.base_lrs = [float(g["lr"]) for g in opt.param_groups]
        self.ratio = 1.0 # current shape value; every group's lr = base lr * ratio


    def update(self, tokens_seen: int) -> None:
        p = min(tokens_seen / self.max_tokens, 1.0)
        self.ratio = self.default(p)
        for group, base, shape in zip(self.opt.param_groups, self.base_lrs, self.shapes):
            lr = base * shape(p)
            if torch.is_tensor(group["lr"]):
                group["lr"].fill_(lr)
            else:
                group["lr"] = lr