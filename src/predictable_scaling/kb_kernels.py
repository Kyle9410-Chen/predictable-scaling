"""Fused weighted gather for sparse KB lookups (PKM / Memory+).

    out[t] = sum_j w[t, j] * E[idx[t, j]]          E [N, D], idx/w [T, K]

Drop-in for F.embedding_bag(idx, E, mode="sum", per_sample_weights=w), whose CUDA
kernels reach only ~15% (fwd) / ~8% (bwd) of H200 bandwidth in our benchmark.

Forward : one program per (token, D-block); loops over K, fp32 accumulation.
Backward, two kernels:
  dw[t, j] = <grad_out[t], E[idx[t, j]]>   token-major, per-D-block partials summed after
                                            (no atomics, deterministic)
  dE[r]    = sum_{(t,j): idx=r} w[t,j] * grad_out[t]
            lookups sorted by row (CSR via searchsorted); one program per (row, D-block)
            sums its hits and writes the row once (no atomics, deterministic, no memset).
            A collapsed layer puts many hits on few rows, so those programs run long.

Set PS_KB_TRITON=0 to fall back to F.embedding_bag (A/B and CPU use it automatically).
"""
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

USE_TRITON = os.environ.get("PS_KB_TRITON", "1") != "0"

BLOCK_K = 16
FWD_BLOCK_D, FWD_WARPS = 256, 4
BWD_BLOCK_D, BWD_WARPS = 256, 4      # dw kernel
DE_BLOCK_M, DE_BLOCK_D, DE_WARPS = 16, 128, 4   # dE kernel: hits per iteration, D-block


@triton.jit
def _wgather_fwd(E, IDX, W, OUT, K, D, stride_e,
                 BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    md = offs_d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        i = tl.load(IDX + t * K + offs_k, mask=mk, other=0).to(tl.int64)
        w = tl.load(W + t * K + offs_k, mask=mk, other=0.0).to(tl.float32)
        e = tl.load(E + i[:, None] * stride_e + offs_d[None, :],
                    mask=mk[:, None] & md[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w[:, None] * e, axis=0)
    tl.store(OUT + t * D + offs_d, acc.to(OUT.dtype.element_ty), mask=md)


@triton.jit
def _wgather_bwd_dw(GO, E, IDX, DWP, T, K, D, stride_e,
                    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr):
    # dw partial over one D-block: DWP[pd, t, j] = <go[t, blk], E[idx[t, j], blk]>
    t = tl.program_id(0).to(tl.int64)
    pd = tl.program_id(1)
    offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
    md = offs_d < D
    go = tl.load(GO + t * D + offs_d, mask=md, other=0.0).to(tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        i = tl.load(IDX + t * K + offs_k, mask=mk, other=0).to(tl.int64)
        e = tl.load(E + i[:, None] * stride_e + offs_d[None, :],
                    mask=mk[:, None] & md[None, :], other=0.0).to(tl.float32)
        tl.store(DWP + (pd * T + t) * K + offs_k, tl.sum(e * go[None, :], axis=1), mask=mk)


@triton.jit
def _wgather_bwd_dE(GO, OFF, TOK, WS, DE, D, stride_e,
                    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    # CSR over rows: lookups sorted by row, OFF[r]:OFF[r+1] are row r's hits.
    # dE[r, blk] = sum_hits w * go[tok, blk]; every row written once, no atomics.
    r = tl.program_id(0).to(tl.int64)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    md = offs_d < D
    lo = tl.load(OFF + r)
    hi = tl.load(OFF + r + 1)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for m0 in range(lo, hi, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mm = offs_m < hi
        tok = tl.load(TOK + offs_m, mask=mm, other=0)
        w = tl.load(WS + offs_m, mask=mm, other=0.0).to(tl.float32)
        g = tl.load(GO + tok[:, None] * D + offs_d[None, :],
                    mask=mm[:, None] & md[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w[:, None] * g, axis=0)
    tl.store(DE + r * stride_e + offs_d, acc.to(DE.dtype.element_ty), mask=md)


@torch.library.custom_op("predictable_scaling::weighted_gather", mutates_args=())
def _weighted_gather(E: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    E, idx, w = E.contiguous(), idx.contiguous(), w.contiguous()
    T, K = idx.shape
    D = E.shape[1]
    out = torch.empty(T, D, device=E.device, dtype=E.dtype)
    _wgather_fwd[(T, triton.cdiv(D, FWD_BLOCK_D))](
        E, idx, w, out, K, D, E.stride(0),
        BLOCK_K=BLOCK_K, BLOCK_D=FWD_BLOCK_D, num_warps=FWD_WARPS)
    return out


@_weighted_gather.register_fake
def _(E, idx, w):
    return E.new_empty(idx.shape[0], E.shape[1])


@torch.library.custom_op("predictable_scaling::weighted_gather_bwd", mutates_args=())
def _weighted_gather_bwd(go: torch.Tensor, E: torch.Tensor, idx: torch.Tensor,
                         w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    go, E, idx, w = go.contiguous(), E.contiguous(), idx.contiguous(), w.contiguous()
    T, K = idx.shape
    D = E.shape[1]
    nD = triton.cdiv(D, BWD_BLOCK_D)
    dwp = torch.empty(nD, T, K, device=E.device, dtype=torch.float32)
    _wgather_bwd_dw[(T, nD)](go, E, idx, dwp, T, K, D, E.stride(0),
                             BLOCK_K=BLOCK_K, BLOCK_D=BWD_BLOCK_D, num_warps=BWD_WARPS)
    dw = dwp.sum(0)
    N = E.shape[0]
    rows, order = idx.reshape(-1).sort()
    off = torch.searchsorted(rows, torch.arange(N + 1, device=E.device, dtype=rows.dtype))
    dE = torch.empty(E.shape, device=E.device, dtype=E.dtype)
    _wgather_bwd_dE[(N, triton.cdiv(D, DE_BLOCK_D))](
        go, off, order // K, w.reshape(-1)[order], dE, D, dE.stride(0),
        BLOCK_M=DE_BLOCK_M, BLOCK_D=DE_BLOCK_D, num_warps=DE_WARPS)
    return dE, dw.to(w.dtype)


@_weighted_gather_bwd.register_fake
def _(go, E, idx, w):
    return torch.empty_like(E), torch.empty_like(w)


def _setup_context(ctx, inputs, output):
    E, idx, w = inputs
    ctx.save_for_backward(E, idx, w)


def _backward(ctx, go):
    E, idx, w = ctx.saved_tensors
    dE, dw = _weighted_gather_bwd(go, E, idx, w)
    return dE, None, dw


_weighted_gather.register_autograd(_backward, setup_context=_setup_context)


def weighted_gather(E: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_j w[t, j] * E[idx[t, j]] -> [T, D]. idx, w: [T, K]."""
    if USE_TRITON and E.is_cuda:
        return _weighted_gather(E, idx, w)
    return F.embedding_bag(idx, E, mode="sum", per_sample_weights=w)
