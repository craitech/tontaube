"""cuBLAS fp32 for the CB0 layer shapes at prompt row counts: which way of calling it is fastest on this GPU.

LITE_DENSE_PREFILL=transient with an fp32 scratch (GPUs below compute capability 7.0) spends most of the CB0 prefill
in the fp32 matrix products (GTX 1070 Ti, 151 rows: 129 of 170 ms, 3.3 TFLOPS of about 8.2). This script times, for
each layer shape (qkv, o, gate_up, down) and row count M, inside CUDA graphs:

  tn        F.linear(x, W): what the server calls (W as unpacked, [N, K])
  nn        x @ Wt with the scratch written transposed ([K, N])
  wx        (W @ x^T)^T: the weight as the left operand (output transposed, copy included)
  lt        tn through cuBLASLt instead of cuBLAS (torch.backends.cuda.preferred_blas_library)
  pad64 / pad128   tn with the rows padded to a multiple of 64 / 128 (time of the padded product)
  split128  tn in pieces of 128 rows

and prints ms per prefill (x28 layers) and TFLOPS for the useful rows. Random data, no model files, about a minute.
TF32 is switched off (Ampere and later would otherwise round fp32 products to TF32).

    python scripts/bench_sgemm_shapes.py [--rows 64,128,151,160,192,246,256] [--json out.json]
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

SHAPES = {"qkv": (4096, 2048), "o": (2048, 2048), "gate_up": (12288, 2048), "down": (2048, 6144)}


def timed(run, reps: int = 10, rounds: int = 5) -> float:
    """ms per call, replayed as a CUDA graph of `reps` calls; median of `rounds` replays."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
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
    ap.add_argument("--rows", default="64,128,151,160,192,246,256")
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    prop = torch.cuda.get_device_properties(dev)
    print(f"{prop.name} (compute capability {prop.major}.{prop.minor}), torch {torch.__version__}; "
          f"ms per prefill ({a.layers} layers), TFLOPS of the useful rows", flush=True)
    torch.manual_seed(0)
    w = {name: torch.randn(n, k, device=dev) * 0.02 for name, (n, k) in SHAPES.items()}
    wt = {name: m.t().contiguous() for name, m in w.items()}
    rows = [int(r) for r in a.rows.split(",")]
    res = {"gpu": prop.name, "capability": f"{prop.major}.{prop.minor}", "torch": torch.__version__, "ms": {}}

    def variants(name, m):
        W, Wt = w[name], wt[name]
        k = W.shape[1]
        x = torch.randn(m, k, device=dev)
        out = {"tn": lambda: F.linear(x, W), "nn": lambda: x @ Wt, "wx": lambda: (W @ x.t()).t().contiguous()}
        for p in (64, 128):
            mp = -(-m // p) * p
            if mp != m:
                xp = torch.randn(mp, k, device=dev)
                out[f"pad{p}"] = (lambda xp=xp: F.linear(xp, W))
        if m > 128:
            out["split128"] = lambda: [F.linear(x[i:i + 128], W) for i in range(0, m, 128)]
        return out

    with torch.inference_mode():
        for m in rows:
            line = {}
            for name in SHAPES:
                for var, fn in variants(name, m).items():
                    line[var] = line.get(var, 0.0) + timed(fn)
                try:
                    torch.backends.cuda.preferred_blas_library("cublaslt")
                    W = w[name]
                    x = torch.randn(m, W.shape[1], device=dev)
                    line["lt"] = line.get("lt", 0.0) + timed(lambda: F.linear(x, W))
                except Exception as exc:                     # not every build / GPU has cuBLASLt for this
                    line["lt"] = float("nan")
                    print("  cublaslt:", exc)
                finally:
                    torch.backends.cuda.preferred_blas_library("cublas")
            flops = 2 * m * sum(n * k for n, k in SHAPES.values())
            line = {v: a.layers * t for v, t in line.items()}
            res["ms"][str(m)] = line
            print(f"  rows {m:4d}: " + ", ".join(f"{v} {t:.1f} ms ({a.layers * flops / t / 1e9:.2f} TF)"
                                                 for v, t in line.items()), flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
