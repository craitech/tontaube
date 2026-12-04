"""Triton kernels of the flow head's sampling loop (one launch per step part instead of a chain of small ops)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ln_modulate_kernel(h_ptr, mod_ptr, out_ptr, N, stride_mod, eps, BLOCK: tl.constexpr):
    """out = layer_norm(h) * (1 + scale) + shift, per row; a row of mod is [shift | scale | ...].

    The norm runs in fp32 and (1 + scale) is rounded to the activation dtype first, as the reference does
    (layer norm in fp32, the modulation parameters in bf16).
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(h_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    d = tl.where(mask, x - mean, 0.0)
    y = d / tl.sqrt(tl.sum(d * d, axis=0) / N + eps)
    dt = out_ptr.dtype.element_ty
    shift = tl.load(mod_ptr + row * stride_mod + offs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(mod_ptr + row * stride_mod + N + offs, mask=mask, other=0.0).to(tl.float32)
    gain = (1.0 + scale).to(dt).to(tl.float32)
    tl.store(out_ptr + row * N + offs, (y * gain + shift).to(dt), mask=mask)


def ln_modulate(h: torch.Tensor, mod: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """h [M, N], mod [M, >= 2N] (shift, scale, ...) -> layer_norm(h) * (1 + scale) + shift in h.dtype."""
    M, N = h.shape
    out = torch.empty_like(h)
    _ln_modulate_kernel[(M,)](h, mod, out, N, mod.stride(0), eps, BLOCK=triton.next_power_of_2(N), num_warps=8)
    return out


@triton.jit
def _flow_step_kernel(x_ptr, v_ptr, z_ptr, xf_ptr, xa_ptr, n, t, t1, keep, fresh,
                      HAS_Z: tl.constexpr, BLOCK: tl.constexpr):
    """One sampler update in fp32: x1 = x + (1 - t) v, eps = x - t v, eps = keep * eps + fresh * z,
    x' = t1 * x1 + (1 - t1) * eps. Writes x' in fp32 (the state) and in the activation dtype (the next input)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = x + (1.0 - t) * v
    eps = x - t * v
    if HAS_Z:
        eps = keep * eps + fresh * tl.load(z_ptr + offs, mask=mask, other=0.0)
    y = t1 * x1 + (1.0 - t1) * eps
    tl.store(xf_ptr + offs, y, mask=mask)
    tl.store(xa_ptr + offs, y.to(xa_ptr.dtype.element_ty), mask=mask)


def flow_step(x: torch.Tensor, v: torch.Tensor, z: torch.Tensor | None, t: float, t1: float,
              keep: float, fresh: float, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M, D] fp32 state, v [M, D] predicted velocity, z [M, D] fp32 fresh noise or None -> (x' fp32, x' dtype)."""
    xf = torch.empty_like(x)
    xa = torch.empty(x.shape, device=x.device, dtype=dtype)
    n = x.numel()
    _flow_step_kernel[(triton.cdiv(n, 1024),)](
        x, v, z if z is not None else x, xf, xa, n, t, t1, keep, fresh,
        HAS_Z=z is not None, BLOCK=1024, num_warps=4,
    )
    return xf, xa
