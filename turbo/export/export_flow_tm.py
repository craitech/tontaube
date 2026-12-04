"""The flow head's time tables for other step counts: OUT/flow_tm.bin, `flow.tm.N` [N, 768] float32 per count N.

vvd1 / turbo_run `--flow-steps N` (N other than the export's 24) read `flow.tm.N` from `<adapter dir>/flow_tm.bin`.
The table is what misc.bin's `flow.tm` is for 24 steps and what the reference computes on the fly: the uniform grid
tau_i = i / N (python float division, then a float32 tensor as FlowHead.sample's torch.full makes it), embedded by the
package's `timestep_embedding` and passed through the head's `t_mlp`. Nothing else of the sampler depends on N (solver,
churn, noise scale, renoise are constants of misc.bin; the C++ computes t_i = i / N and 1 - t_i itself).
The default adapter folders keep working without this file: it is only read when the step count is not 24.

  python -m turbo.export.export_flow_tm --pkg PACKAGE --out DIR [--steps 16,12,8,6,4]
  python -m turbo.export.export_flow_tm --pkg PACKAGE --check DIR/misc.bin   # N = 24 against misc.bin's own flow.tm (bit for bit)
"""
import argparse
import json
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import ttlm  # noqa: E402
from .export_adapter import timestep_embedding  # noqa: E402


def time_tables(pkg, counts):
    """{N: tm [N, head_width] float32}: t_mlp(timestep_embedding(i / N)), exactly as export_vvd1.misc_file does for the package's N."""
    from safetensors.torch import load_file
    pkg = Path(pkg)
    cfg = json.loads((pkg / "adapter" / "config.json").read_text())
    W = {}
    for f in cfg["files"]:
        W.update(load_file(str(pkg / "adapter" / f["path"])))
    width = cfg["model"]["head_width"]
    t_mlp = torch.nn.Sequential(torch.nn.Linear(256, width), torch.nn.SiLU(), torch.nn.Linear(width, width))
    t_mlp.load_state_dict({k: W["head.t_mlp." + k] for k in ("0.weight", "0.bias", "2.weight", "2.bias")})
    out = {}
    for n in counts:
        ts = [i / n for i in range(n + 1)]
        with torch.no_grad():
            out[n] = torch.cat([t_mlp(timestep_embedding(torch.full((1,), ts[i]))) for i in range(n)], 0).float()
    return out


def write(path, tables):
    wr = ttlm.Writer()
    for n, tm in sorted(tables.items(), reverse=True):
        wr.add(f"flow.tm.{n}", tm)
    wr.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--steps", default="16,12,8,6,4")
    ap.add_argument("--check", default="", help="misc.bin: compare the N = 24 table with its flow.tm")
    a = ap.parse_args(argv)
    pkg = Path(a.pkg)
    if a.check:
        mine = time_tables(pkg, [24])[24].numpy()
        theirs = ttlm.read(a.check)["flow.tm"]
        print(f"N = 24 against {a.check}: shapes {mine.shape} {theirs.shape}, bit-identical {np.array_equal(mine, theirs)}, "
              f"max abs diff {np.abs(mine - theirs).max():.3g}")
        return
    assert a.out, "--out DIR"
    counts = [int(v) for v in a.steps.split(",") if v]
    tables = time_tables(pkg, counts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "flow_tm.bin", tables)
    print(f"{out / 'flow_tm.bin'}: " + ", ".join(f"flow.tm.{n} {tuple(t.shape)}" for n, t in sorted(tables.items(), reverse=True)))


if __name__ == "__main__":
    main()
