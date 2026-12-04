"""Weight-only quantized linear layers for the lite backend.

Formats (see tontaube.lite.gpu.kernels for the packed layout):
  bits=16  bf16 weights, plain cuBLAS
  bits=8   uint8 codes, asymmetric (scale, min) per group of `group` inputs
  bits=4   packed uint8 nibbles, asymmetric (scale, min) per group

Decode steps (few rows) use a fused Triton GEMV that reads the packed codes
directly; prefill dequantizes the layer to a temporary bf16 matrix and uses
cuBLAS, which is much faster than any weight-only kernel at large M.

LITE_DENSE_PREFILL (default off) keeps that bf16 matrix instead of rebuilding
it per call (QLinear.keep_dense): the same values at cuBLAS speed for the
many-row calls, for the memory of a bf16 copy of the chosen codebook models'
quantized layers. Values: off, cb0, all, or a list such as cb0,cb1. With the
copy, the row count from which cuBLAS on it beats the GEMV is measured per
weight shape when the copy is made (dense_crossover; on an A10G the GEMV at
64 rows is several times slower than the copy).

The item `transient` (alone, or with a list: cb0,transient) gives every other
codebook model a transient dense path instead (TransientDense): each many-row
call unpacks the layer into one scratch matrix per model, reused by every
layer and call, and runs cuBLAS on it. The scratch dtype is
LITE_DENSE_PREFILL_DTYPE: auto (default: fp32 on GPUs without tensor cores,
compute capability below 7.0, where bf16 has no fast matrix product; the
activation dtype, bf16, from 7.0 on, the GPUs the tensor-core kernels run on),
fp32 or bf16. (fp16 is not
offered: the CB0 model's activations overflow it, NaN states on the A10G.) The
extra memory is the largest decoder-layer matrix in that dtype; the row count from which it beats
the GEMV is measured as for the copy (transient_crossover). With bf16 scratch
the values are those of the copy (and, above 64 rows, of the default path);
with fp32 the weights are not rounded to bf16, as in the GEMV.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# Up to this many rows the fused GEMV beats dequantize + cuBLAS (weights are
# read once instead of being expanded to bf16 for every call).
GEMV_MAX_ROWS = 64
DENSE_PREFILL_ENV = "LITE_DENSE_PREFILL"


DENSE_PREFILL_DTYPE_ENV = "LITE_DENSE_PREFILL_DTYPE"
DENSE_PREFILL_TRANSPOSE_ENV = "LITE_DENSE_PREFILL_TRANSPOSE"
TRANSIENT = "transient"
_SCRATCH_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _dense_prefill_items(environ=None) -> tuple[str, list[str]]:
    environ = os.environ if environ is None else environ
    raw = environ.get(DENSE_PREFILL_ENV, "off").strip().lower()
    if raw in ("", "off", "0", "none"):
        return raw, []
    return raw, [item.strip() for item in raw.split(",")]


def dense_prefill_codebooks(n_codebooks: int, environ=None) -> set[int]:
    """The codebook models whose quantized layers keep a bf16 copy for many-row calls (LITE_DENSE_PREFILL)."""
    raw, items = _dense_prefill_items(environ)
    out = set()
    for item in items:
        if item == "all":
            out.update(range(n_codebooks))
        elif item == TRANSIENT:
            continue
        elif item.startswith("cb") and item[2:].isdigit() and int(item[2:]) < n_codebooks:
            out.add(int(item[2:]))
        else:
            raise ValueError(f"unsupported {DENSE_PREFILL_ENV} {raw!r}; expected off, all, transient, or a list "
                             "such as cb0,cb1 (cb0,transient: a copy for CB0, the transient path for the others)")
    return out


def transient_prefill_codebooks(n_codebooks: int, environ=None) -> set[int]:
    """The codebook models whose many-row calls unpack into a reused scratch matrix (LITE_DENSE_PREFILL item
    `transient`): every model that keeps no copy."""
    _, items = _dense_prefill_items(environ)
    if TRANSIENT not in items:
        return set()
    return set(range(n_codebooks)) - dense_prefill_codebooks(n_codebooks, environ)


def transient_dtype(device: torch.device, environ=None) -> torch.dtype:
    """Scratch dtype of the transient dense path (LITE_DENSE_PREFILL_DTYPE). auto: fp32 below compute capability
    7.0 (no tensor cores: Pascal has no fast bf16 product, cuBLAS in fp32 takes 170 instead of 263 ms for CB0's
    151-row prefill on a GTX 1070 Ti), bf16 from 7.0 on, where the tensor-core kernels run (tontaube.lite.gpu.arch's
    threshold). On 7.x (Volta, Turing: fp16 tensor cores only) bf16 runs the default path's product at least, with
    the faster unpack; fp32 there is not measured. fp16 is not offered: the codebook models' activations overflow
    it."""
    from tontaube.lite.gpu.arch import TENSOR_CORE_CAPABILITY

    environ = os.environ if environ is None else environ
    raw = environ.get(DENSE_PREFILL_DTYPE_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        if device.type != "cuda":
            return torch.float32
        return torch.bfloat16 if torch.cuda.get_device_capability(device) >= TENSOR_CORE_CAPABILITY else torch.float32
    if raw not in _SCRATCH_DTYPES:
        raise ValueError(f"unsupported {DENSE_PREFILL_DTYPE_ENV} {raw!r}; expected auto, fp32 or bf16")
    return _SCRATCH_DTYPES[raw]


def transient_transposed(environ=None) -> bool:
    """LITE_DENSE_PREFILL_TRANSPOSE (default 0): the scratch holds W^T, the product is x @ W^T without a transposed
    operand (cuBLAS "NN" instead of "TN"); an A10G runs it in fp32 7 % faster at 151 rows, 32 % at 64. With a bf16
    scratch the values then differ from the default path's (other summation order)."""
    environ = os.environ if environ is None else environ
    raw = environ.get(DENSE_PREFILL_TRANSPOSE_ENV, "0").strip().lower()
    if raw not in ("0", "1", "", "off", "on"):
        raise ValueError(f"unsupported {DENSE_PREFILL_TRANSPOSE_ENV} {raw!r}; expected 0 or 1")
    return raw in ("1", "on")


class TransientDense:
    """The scratch matrix of one model's transient dense path: each many-row call of a quantized layer unpacks
    the layer into it and runs cuBLAS on it, so no second copy of the weights stays resident. One per model:
    a model's calls run in order on its engine's stream (as its KV pool and graph buffers already require), so
    the next layer's unpack never overwrites a matrix that is still being read. transposed: the scratch holds W^T
    (LITE_DENSE_PREFILL_TRANSPOSE)."""

    def __init__(self, layers: list["QLinear"], dtype: torch.dtype, device, transposed: bool = False):
        self.dtype = dtype
        self.transposed = transposed
        size = max((q.n_out * q.k_in for q in layers if q.weight is None), default=0)
        self.buf = torch.empty(size, device=device, dtype=dtype)

    def nbytes(self) -> int:
        return self.buf.numel() * self.buf.element_size()

    def matrix(self, q: "QLinear") -> torch.Tensor:
        """q's dequantized matrix in the scratch dtype (valid until the next call)."""
        from tontaube.lite.gpu.kernels import unpack_into

        shape = (q.k_in, q.n_out) if self.transposed else (q.n_out, q.k_in)
        w = self.buf[:q.n_out * q.k_in].view(shape)
        return unpack_into(q.codes, q.scales, q.mins, q.spec.bits, q.spec.group, w, transposed=self.transposed)

    def linear(self, q: "QLinear", x2: torch.Tensor) -> torch.Tensor:
        """x2 @ W^T (+ bias) through the scratch, in x2's dtype."""
        w = self.matrix(q)
        x = x2 if x2.dtype == self.dtype else x2.to(self.dtype)
        bias = None if q.bias is None else q.bias.to(self.dtype)
        if self.transposed:
            y = torch.matmul(x, w) if bias is None else torch.addmm(bias, x, w)
        else:
            y = F.linear(x, w, bias)
        return y if y.dtype == x2.dtype else y.to(x2.dtype)


_CROSSOVER: dict[tuple, int] = {}
_CROSSOVER_LOCK = threading.Lock()
CROSSOVER_ROWS = (1, 2, 4, 8, 16, 32, 64)
_MEASURE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _measure_stream(dev: torch.device) -> torch.cuda.Stream:
    """One side stream per device for every crossover measurement: cuBLAS keeps a workspace (about 22 MiB on an
    A10G) for each stream it has run on, so a new stream per weight shape kept about 0.45 GiB for the shapes of
    four codebook models."""
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    if index not in _MEASURE_STREAMS:
        _MEASURE_STREAMS[index] = torch.cuda.Stream(device=dev)
    return _MEASURE_STREAMS[index]


def dense_crossover(q: "QLinear") -> int:
    """Fewest rows from which F.linear on q's dense copy is faster than the GEMV on its codes, for every row count
    of CROSSOVER_ROWS from there to GEMV_MAX_ROWS (GEMV_MAX_ROWS + 1: never). Measured once per weight shape and
    device, both inside a CUDA graph as the decode and prompt graphs run them (an eager loop would time the
    GEMV's launch, not the kernel), outside graph capture; the caller's GPU should be otherwise idle."""
    dev = q.codes.device
    key = (q.spec.bits, q.spec.group, q.n_out, q.k_in, q.bias is not None, torch.cuda.get_device_name(dev))
    return _crossover(q, key, q.dense_copy.dtype, lambda xm: F.linear(xm, q.dense_copy, q.bias))


def transient_crossover(q: "QLinear", dtype=torch.bfloat16) -> int:
    """As dense_crossover, for the transient path (unpack into q.transient's scratch, then cuBLAS) against the
    GEMV, with activations of `dtype`."""
    from tontaube.lite.gpu.arch import use_fma_kernels

    dev = q.codes.device
    key = (TRANSIENT, q.transient.dtype, q.transient.transposed, dtype, use_fma_kernels(dev), q.spec.bits,
           q.spec.group, q.n_out, q.k_in, q.bias is not None, torch.cuda.get_device_name(dev))
    return _crossover(q, key, dtype, lambda xm: q.transient.linear(q, xm))


def _crossover(q: "QLinear", key: tuple, dtype: torch.dtype, dense) -> int:
    from tontaube.lite.gpu.kernels import qgemv
    from tontaube.lite.gpu.tuning import _time

    dev = q.codes.device
    with _CROSSOVER_LOCK:
        if key in _CROSSOVER:
            return _CROSSOVER[key]
        x = torch.randn(max(CROSSOVER_ROWS), q.k_in, device=dev, dtype=dtype)
        faster = []
        stream = _measure_stream(dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.inference_mode(), torch.cuda.stream(stream):
            for m in CROSSOVER_ROWS:
                xm = x[:m].contiguous()
                gemv = _time(lambda: qgemv(xm, q.codes, q.scales, q.mins, q.spec.bits, q.spec.group, q.n_out, q.bias))
                dense_ms = _time(lambda: dense(xm))
                faster.append(dense_ms < gemv)
        torch.cuda.current_stream(dev).wait_stream(stream)
        rows = GEMV_MAX_ROWS + 1
        for m, f in reversed(list(zip(CROSSOVER_ROWS, faster))):
            if not f:
                break
            rows = m
        _CROSSOVER[key] = rows
        return rows


@dataclass(frozen=True)
class QuantSpec:
    bits: int = 16
    group: int = 128

    def __str__(self) -> str:
        return "bf16" if self.bits == 16 else f"int{self.bits}g{self.group}"


def quantize_rtn(w: torch.Tensor, bits: int, group: int):
    """Round-to-nearest asymmetric group quantization.

    Returns (codes uint8 [N, K or K/2], scales fp16 [N, K/group], mins fp16).
    Scales/mins are rounded to fp16 *before* computing the codes so the
    stored parameters reproduce exactly what was optimized.
    """
    N, K = w.shape
    if K % group:
        raise ValueError(f"K={K} is not divisible by group={group}")
    qmax = (1 << bits) - 1
    wg = w.float().reshape(N, K // group, group)
    mn = wg.amin(-1)
    mx = wg.amax(-1)
    scale = ((mx - mn) / qmax).clamp(min=1e-8).half()
    mn = mn.half()
    q = torch.round((wg - mn.float()[..., None]) / scale.float()[..., None]).clamp_(0, qmax)
    return pack_codes(q.reshape(N, K).to(torch.uint8), bits), scale, mn


def pack_codes(q: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return q.contiguous()
    if bits == 4:
        return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    raise ValueError(f"unsupported bits={bits}")


def unpack_codes(codes: torch.Tensor, bits: int, k: int) -> torch.Tensor:
    if bits == 8:
        return codes
    out = torch.empty((codes.shape[0], k), dtype=torch.uint8, device=codes.device)
    out[:, 0::2] = codes & 0xF
    out[:, 1::2] = codes >> 4
    return out


def dequantize_ref(codes, scales, mins, bits: int, group: int, k: int) -> torch.Tensor:
    """Reference (non-Triton) dequantization, fp32."""
    q = unpack_codes(codes, bits, k).float()
    n = q.shape[0]
    q = q.reshape(n, k // group, group)
    return (q * scales.float()[..., None] + mins.float()[..., None]).reshape(n, k)


class QLinear:
    """y = x @ W^T + b with bf16 or weight-only int8/int4 storage."""

    def __init__(self, n_out: int, k_in: int, spec: QuantSpec, bias: torch.Tensor | None,
                 weight: torch.Tensor | None = None, codes=None, scales=None, mins=None):
        self.n_out, self.k_in, self.spec = n_out, k_in, spec
        self.bias = bias
        self.weight = weight
        self.codes, self.scales, self.mins = codes, scales, mins
        self.dense_copy: torch.Tensor | None = None      # keep_dense()
        self.transient: TransientDense | None = None      # use_transient()
        self.dense_from = GEMV_MAX_ROWS + 1               # keep_dense() / use_transient(): from this many rows on

    @classmethod
    def from_weight(cls, w: torch.Tensor, bias: torch.Tensor | None, spec: QuantSpec,
                    device, dtype=torch.bfloat16) -> "QLinear":
        n, k = w.shape
        b = bias.to(device=device, dtype=dtype) if bias is not None else None
        if spec.bits == 16:
            return cls(n, k, spec, b, weight=w.to(device=device, dtype=dtype).contiguous())
        group = k if spec.group <= 0 or spec.group > k or k % spec.group else spec.group
        spec = QuantSpec(spec.bits, group)
        codes, scales, mins = quantize_rtn(w.to(device), spec.bits, group)
        return cls(n, k, spec, b, codes=codes, scales=scales, mins=mins)

    @classmethod
    def from_quantized(cls, n: int, k: int, spec: QuantSpec, bias, codes, scales, mins) -> "QLinear":
        return cls(n, k, spec, bias, codes=codes, scales=scales, mins=mins)

    def nbytes(self) -> int:
        tensors = [self.weight, self.codes, self.scales, self.mins, self.bias]
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)

    def keep_dense(self, dtype=torch.bfloat16) -> int:
        """Keep the dequantized matrix for the many-row calls (LITE_DENSE_PREFILL): the values dense() computes
        per call, computed once; calls from the measured row count on (dense_crossover) use it instead of the GEMV.
        Returns the bytes it takes (0 for a bf16 layer, which is dense already)."""
        if self.weight is not None:
            return 0
        if self.dense_copy is None or self.dense_copy.dtype != dtype:
            self.dense_copy = None
            self.dense_copy = self.dense(dtype)
            self.dense_from = dense_crossover(self) if self.codes.is_cuda else GEMV_MAX_ROWS + 1
        return self.dense_copy.numel() * self.dense_copy.element_size()

    def use_transient(self, scratch: TransientDense, dtype=torch.bfloat16) -> None:
        """Many-row calls unpack into `scratch` and run cuBLAS there (LITE_DENSE_PREFILL=transient): every call
        above GEMV_MAX_ROWS rows, and from the measured row count on (transient_crossover, activations of `dtype`)
        below it. No effect on a bf16 layer or one with a dense copy."""
        if self.weight is not None or self.dense_copy is not None:
            return
        self.transient = scratch
        self.dense_from = transient_crossover(self, dtype) if self.codes.is_cuda else GEMV_MAX_ROWS + 1

    def dense(self, dtype=torch.bfloat16) -> torch.Tensor:
        if self.weight is not None:
            return self.weight
        if self.dense_copy is not None and self.dense_copy.dtype == dtype:
            return self.dense_copy
        from tontaube.lite.gpu.kernels import dequantize, unpack_into, unpack_kernel_enabled

        if not unpack_kernel_enabled():   # LITE_UNPACK_KERNEL=0: the kernel dense() used before unpack_into
            return dequantize(self.codes, self.scales, self.mins, self.spec.bits,
                              self.spec.group, self.n_out, self.k_in, dtype=dtype)
        # unpack_into writes the values of kernels.dequantize() (the same bits: tests/test_lite_transient_prefill.py)
        # with each code byte read once: CB0's 112 matrices in 8.7 instead of 23.3 ms on an A10G.
        out = torch.empty((self.n_out, self.k_in), device=self.codes.device, dtype=dtype)
        return unpack_into(self.codes, self.scales, self.mins, self.spec.bits, self.spec.group, out)

    def rows(self, idx: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
        """Dequantized rows W[idx] (embedding lookup through a tied matrix)."""
        if self.weight is not None:
            return self.weight[idx].to(dtype)
        codes = unpack_codes(self.codes[idx], self.spec.bits, self.k_in).float()
        g = self.spec.group
        codes = codes.view(len(idx), self.k_in // g, g)
        w = codes * self.scales[idx].float()[..., None] + self.mins[idx].float()[..., None]
        return w.view(len(idx), self.k_in).to(dtype)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            return F.linear(x, self.weight, self.bias)
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.shape[0] <= GEMV_MAX_ROWS and x2.shape[0] < self.dense_from:
            from tontaube.lite.gpu.kernels import qgemv

            y = qgemv(x2.contiguous(), self.codes, self.scales, self.mins,
                      self.spec.bits, self.spec.group, self.n_out, self.bias)
        elif self.transient is not None:
            y = self.transient.linear(self, x2)
        else:
            y = F.linear(x2, self.dense(x.dtype), self.bias)
        return y.reshape(*shape[:-1], self.n_out)
