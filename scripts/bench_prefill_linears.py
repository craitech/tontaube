"""Time the many-row products of a codebook model's quantized layers on this GPU, per way of computing them.

The CB0 model's prompt prefill is its 112 quantized matrices (28 layers x qkv, o, gate_up, down) applied to the
prompt's rows. This script builds one int4 layer of each shape (random weights, quantized as the bundle is: int4,
groups of 64) and times, inside CUDA graphs as the server runs them, for each row count:

  gemv          the quantized GEMV (tensor-core kernel, or the FMA kernel with LITE_FMA_KERNELS=on / on Pascal),
                up to 64 rows
  default       what the server does without LITE_DENSE_PREFILL above 64 rows: dequantize to a new bf16 matrix,
                then cuBLAS in bf16
  transient-X   LITE_DENSE_PREFILL=transient with LITE_DENSE_PREFILL_DTYPE=X: unpack into one reused scratch
                matrix of dtype X, cuBLAS in X (fp32: activations converted to fp32 and the result back to bf16)
  transient-X-t the same with LITE_DENSE_PREFILL_TRANSPOSE=1 (the scratch holds W^T, the product x @ W^T has no
                transposed operand)

and the parts: the unpack alone per dtype and the matrix product alone per dtype. Times are for the whole model
(per-shape time x 28 layers), in ms. No model files are needed.

    python scripts/bench_prefill_linears.py [--rows 16,32,64,151,246] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def timed(run, reps: int = 10, rounds: int = 5) -> float:
    """Milliseconds per call of run(), replayed as a CUDA graph of `reps` calls; the median of `rounds` replays."""
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            for _ in range(reps):
                run()
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    out = []
    for _ in range(rounds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end) / reps)
    return sorted(out)[len(out) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="16,32,64,151,246")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--inter", type=int, default=6144)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--dtypes", default="fp32,bf16")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    from tontaube.lite.gpu import kernels
    from tontaube.lite.gpu.arch import use_fma_kernels
    from tontaube.lite.quant import GEMV_MAX_ROWS, QLinear, QuantSpec

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    h, i, d = a.hidden, a.inter, a.head_dim
    shapes = {"qkv": ((a.heads + 2 * a.kv_heads) * d, h), "o": (h, a.heads * d), "gate_up": (2 * i, h),
              "down": (h, i)}
    spec = QuantSpec(4, a.group)
    layers = {name: QLinear.from_weight(torch.randn(n, k, device=dev) * 0.02, None, spec, dev)
              for name, (n, k) in shapes.items()}
    rows = [int(r) for r in a.rows.split(",")]
    dtypes = [t for t in a.dtypes.split(",") if t]
    biggest = max(n * k for n, k in shapes.values())
    scratch = {t: torch.empty(biggest, device=dev, dtype=DTYPES[t]) for t in dtypes}
    prop = torch.cuda.get_device_properties(dev)
    res = {"gpu": prop.name, "capability": f"{prop.major}.{prop.minor}", "torch": torch.__version__,
           "fma_kernels": use_fma_kernels(dev), "layers": a.layers, "shapes": shapes, "ms": {}}
    print(f"{prop.name} (compute capability {prop.major}.{prop.minor}), torch {torch.__version__}, "
          f"FMA kernels {'on' if res['fma_kernels'] else 'off'}; ms for {a.layers} layers", flush=True)

    with torch.inference_mode():
        parts = {}
        for name, q in layers.items():
            n, k = q.n_out, q.k_in
            parts[f"unpack-old-bf16/{name}"] = timed(lambda: kernels.dequantize(
                q.codes, q.scales, q.mins, 4, q.spec.group, n, k, dtype=torch.bfloat16))
            for t in dtypes:
                w = scratch[t][:n * k].view(n, k)
                parts[f"unpack-{t}/{name}"] = timed(lambda: kernels.unpack_into(q.codes, q.scales, q.mins, 4,
                                                                                q.spec.group, w))
                wt = scratch[t][:n * k].view(k, n)
                parts[f"unpack-{t}-t/{name}"] = timed(lambda: kernels.unpack_into(
                    q.codes, q.scales, q.mins, 4, q.spec.group, wt, transposed=True))
        for key in sorted({p.split("/")[0] for p in parts}):
            res["ms"][key] = a.layers * sum(parts[f"{key}/{name}"] for name in layers)
            print(f"  {key:22s} {res['ms'][key]:8.2f}", flush=True)

        for m in rows:
            x = torch.randn(m, h, device=dev, dtype=torch.bfloat16)
            xi = torch.randn(m, i, device=dev, dtype=torch.bfloat16)
            xs = {"qkv": x, "o": torch.randn(m, a.heads * d, device=dev, dtype=torch.bfloat16), "gate_up": x,
                  "down": xi}
            line = {}
            if m <= GEMV_MAX_ROWS:
                line["gemv"] = sum(timed(lambda: kernels.qgemv(xs[name], q.codes, q.scales, q.mins, 4, q.spec.group,
                                                               q.n_out)) for name, q in layers.items())
            line["default"] = sum(timed(lambda: F.linear(xs[name], q.dense(torch.bfloat16)))
                                  for name, q in layers.items())
            for t in dtypes:
                dt = DTYPES[t]
                tot = mm = 0.0
                for name, q in layers.items():
                    n, k = q.n_out, q.k_in
                    w = scratch[t][:n * k].view(n, k)
                    xin = xs[name]

                    def path():
                        kernels.unpack_into(q.codes, q.scales, q.mins, 4, q.spec.group, w)
                        return F.linear(xin.to(dt), w).to(torch.bfloat16)

                    xd = xin.to(dt)
                    tot += timed(path)
                    mm += timed(lambda: F.linear(xd, w))
                line[f"transient-{t}"] = tot
                line[f"matmul-{t}"] = mm
                tot = 0.0
                for name, q in layers.items():              # LITE_DENSE_PREFILL_TRANSPOSE=1: scratch holds W^T
                    n, k = q.n_out, q.k_in
                    wt = scratch[t][:n * k].view(k, n)
                    xin = xs[name]

                    def path_t():
                        kernels.unpack_into(q.codes, q.scales, q.mins, 4, q.spec.group, wt, transposed=True)
                        return torch.matmul(xin.to(dt), wt).to(torch.bfloat16)

                    tot += timed(path_t)
                line[f"transient-{t}-t"] = tot
            line = {key: a.layers * v for key, v in line.items()}
            res["ms"][str(m)] = line
            print(f"  rows {m:4d}: " + ", ".join(f"{key} {v:.2f}" for key, v in line.items()), flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
