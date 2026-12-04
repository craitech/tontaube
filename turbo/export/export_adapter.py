"""Export the one-token streaming adapter of TontaubeV1.1 Turbo (package layout: `adapter/` with config.json, the
safetensors files and latent_norm.json, plus sampler.json) for the CPU engine. CPU only, no network.

  OUT/trunk.bin   16 trunk layers + final norm + CB1 head         (the engine's Model layout: cfg, L{i}.*, norm, fc1, fc2)
  OUT/cb2.bin     CB2 stage: 3 layers + cb2_norm + CB2 head
  OUT/cb3.bin     CB3 level: 1 layer + cb3_norm + CB3 head
  OUT/cb4..7.bin  CB4..CB7 levels: 1 slim layer (MLP 1024) + norm + head (hidden 512)
  OUT/cond.bin    condition row: 2 layers + out_norm (no head: fc1 / fc2 are 8-row zero placeholders the engine's
                  Model loader needs; never run)
  OUT/flow_tm.bin time tables of other flow-head step counts (export_flow_tm.py), read only for --flow-steps N
  OUT/misc.bin    code tables (the DualCodec codebook tables of adapter/codec_tables.safetensors), input maps, the
                  levels' input / condition maps, head_prev, condition-row maps, flow head (t_mlp of the 24 sampler
                  times precomputed), latent norm, sampler constants

  python -m turbo.export adapter --pkg PACKAGE --linears adapter_int4.safetensors --out DIR

Every quantizable linear layer has the plan name of the server's DirectModel.linears() (trunk.layers.3.qkv,
cb2.head.fc1, flow.blocks.0.fc1, ...). --precision f32: all dense fp32 (the exact port). q8: QuantSpec(8, 128) round to
nearest on every linear whose input size is a whole number of groups, the rest fp32 (biases fp32).
--linears FILE: every linear that FILE (the server's lite format, tontaube/lite/weights.save_linears) holds is taken
from it and converted with CpuLinear (same codes, no re-quantization; its biases as stored there, bf16); the others
as --precision says. --keep-f32 PATTERNS: these linears stay dense fp32 from the package in any case. Only the tensors
of the linears file are read: its metadata entries `source` and `calibration` are skipped by the loader.

The bytes of the .bin files depend on the package and linears file only (no timestamps, no paths).
"""
import argparse
import fnmatch
import json
import math
import os
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import ttlm  # noqa: E402

N_CODES = 4096


def timestep_embedding(t, dim=256, max_period=10000.0):
    """Sinusoidal embedding of the flow head's time (the adapter reference's `timestep_embedding`)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[..., None] * 1000.0 * freqs
    return torch.cat([a.cos(), a.sin()], -1)


def load_package(pkg):
    from safetensors.torch import load_file
    cfg = json.loads((pkg / "adapter" / "config.json").read_text())
    W = {}
    for f in cfg["files"]:
        W.update(load_file(str(pkg / "adapter" / f["path"])))
    return cfg, W


def levels(mc):
    """(plan name, package prefix, depth, ffn, head prefix, head norm key) of the six level rows CB2..CB7."""
    out = [("cb2", "cb2.", len(mc["cb2_layers"]), mc["ffn"], "cb2_head.", "cb2_norm.weight"),
           ("cb3", "cb3.", len(mc["cb3_layers"]), mc["ffn"], "cb3_head.", "cb3_norm.weight")]
    for i in range(mc["cb45_levels"] + mc["cb67_levels"]):
        ffn = mc["cb45_ffn"] if i < mc["cb45_levels"] else mc["cb67_ffn"]
        out.append((f"cb{4 + i}", f"cb45.{i}.", 1, ffn, "head.", "norm.weight"))
    return out


def linear_map(mc):
    """plan name (DirectModel.linears()) -> (package weight keys, concatenated along the outputs; bias key or None)."""
    m = {}

    def stack(name, prefix, n):
        for i in range(n):
            p = f"{prefix}{i}."
            m[f"{name}.layers.{i}.qkv"] = ([p + f"self_attn.{x}_proj.weight" for x in "qkv"], None)
            m[f"{name}.layers.{i}.o"] = ([p + "self_attn.o_proj.weight"], None)
            m[f"{name}.layers.{i}.gate_up"] = ([p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"], None)
            m[f"{name}.layers.{i}.down"] = ([p + "mlp.down_proj.weight"], None)

    def head(name, prefix):
        for fc in ("fc1", "fc2"):
            m[f"{name}.{fc}"] = ([f"{prefix}{fc}.weight"], f"{prefix}{fc}.bias")

    stack("trunk", "layers.", mc["n_layers"])
    head("cb1_head", "audio_head.")
    for n in ("side_proj", "fb_proj", "cond_in"):
        m[n] = ([n + ".weight"], None)
    for name, prefix, depth, _, hp, _ in levels(mc):
        stack(name, prefix + "blocks.", depth)
        head(f"{name}.head", prefix + hp)
        for part in ("r_cur", "r_prev", "head_g", "head_s"):
            m[f"{name}.{part}"] = ([f"{prefix}{part}.weight"], None)
    for i in range(mc["head_prev_codes"]):
        m[f"head_prev.{i}"] = ([f"head_prev.{i}.weight"], None)
    stack("cond_row", "cond_row.blocks.", mc["cond_depth"])
    for n in ("in_proj", "out_proj"):
        m[f"cond_row.{n}"] = ([f"cond_row.{n}.weight"], None)
    for n in ("in_proj", "cond_proj", "out", "final_ada"):
        m[f"flow.{n}"] = ([f"head.{n}.weight"], f"head.{n}.bias")
    for i in range(mc["head_blocks"]):
        for part in ("ada", "fc1", "fc2"):
            m[f"flow.blocks.{i}.{part}"] = ([f"head.blocks.{i}.{part}.weight"], f"head.blocks.{i}.{part}.bias")
    return m


class Linears:
    """Writes the linear layers by plan name: from the --linears file, as q8 (round to nearest) or dense fp32."""

    def __init__(self, W, lmap, precision, prequant, keep_f32=()):
        self.W, self.lmap, self.precision, self.prequant = W, lmap, precision, prequant or {}
        self.keep_f32 = keep_f32
        self.used, self.stats = set(), {}

    def kept(self, name):
        return any(fnmatch.fnmatchcase(name, p) for p in self.keep_f32)

    def weight(self, name):
        keys, bkey = self.lmap[name]
        return torch.cat([self.W[k].float() for k in keys], 0), (self.W[bkey].float() if bkey else None)

    def __call__(self, wr, entry, name):
        w, b = self.weight(name)
        if self.kept(name):
            wr.dense(entry, w, b)
            kind, src = "f32", "kept"
        elif name in self.prequant:
            q = self.prequant[name]
            assert (q.n_out, q.k_in) == tuple(w.shape), (name, q.n_out, q.k_in, tuple(w.shape))
            kind = wr.cpu_linear(entry, q)
            self.used.add(name)
            src = "file"
        elif self.precision == "q8" and w.shape[1] % 128 == 0:
            _, QLinear, QuantSpec, _, _ = ttlm.lite()
            q = QLinear.from_weight(w, None, QuantSpec(8, 128), "cpu", torch.float32)
            kind = wr.cpu_linear(entry, q)
            if b is not None:
                wr.add(entry + ".bias", b)
            src = "rtn"
        else:
            wr.dense(entry, w, b)
            kind, src = "f32", "pkg"
        self.stats[f"{kind}/{src}"] = self.stats.get(f"{kind}/{src}", 0) + 1


def stack_file(path, W, mc, lin, name, prefix, depth, ffn, norm_key, head):
    """An engine Model file. head: (plan name of the head, n_codes) or None (placeholder head)."""
    wr = ttlm.Writer()
    n_local = N_CODES if head else 8
    wr.add("cfg", np.array([mc["d"], depth, mc["n_heads"], mc["n_kv"], mc["head_dim"], ffn, n_local], dtype=np.int32))
    wr.add("cfg_f", np.array([mc["eps"], mc["rope_theta"]], dtype=np.float32))
    for i in range(depth):
        p = f"{prefix}{i}."
        wr.add(f"L{i}.in_norm", W[p + "input_layernorm.weight"].float())
        wr.add(f"L{i}.post_norm", W[p + "post_attention_layernorm.weight"].float())
        wr.add(f"L{i}.q_norm", W[p + "self_attn.q_norm.weight"].float())
        wr.add(f"L{i}.k_norm", W[p + "self_attn.k_norm.weight"].float())
        for part in ("qkv", "o", "gate_up", "down"):
            lin(wr, f"L{i}.{part}", f"{name}.layers.{i}.{part}")
    wr.add("norm", W[norm_key].float())
    if head:
        lin(wr, "fc1", f"{head}.fc1")
        lin(wr, "fc2", f"{head}.fc2")
    else:
        wr.dense("fc1", torch.zeros(8, mc["d"]), None)
        wr.dense("fc2", torch.zeros(8, 8), None)
    wr.save(path)


def misc_file(path, W, mc, lin, pkg, sampler):
    wr = ttlm.Writer()
    fh = sampler["flow_head"]
    assert fh["solver"] == "sde" and fh.get("t_shift", 1.0) == 1.0 and fh.get("cfg_scale", 1.0) == 1.0, fh
    steps = int(fh["steps"])
    norm = json.loads((pkg / "adapter" / "latent_norm.json").read_text())
    lv = levels(mc)
    wr.add("cfg_misc", np.array([mc["pad_row"], steps, mc["window"], mc["head_blocks"], 125, len(lv),
                                 mc["head_prev_codes"]], dtype=np.int32))
    # the sampler's constants exactly as torch uses them (python floats cast to float32 in the tensor ops)
    keep = math.sqrt(max(0.0, 1.0 - fh["churn"] ** 2))
    wr.add("cfg_misc_f", np.array([fh["noise_scale"], keep, fh["churn"] * fh["renoise"], norm["scale"], fh["churn"]],
                                  dtype=np.float32))
    wr.add("centroids", W["centroids"].float())
    wr.add("cb1_vecs", W["cb1_vecs"].float())
    # 1024-d code vectors of CB1..CB7: [7, 4096, 1024] (cb2.ac_tables = CB1..CB3, cb45.N.table = CB4..CB7)
    wr.add("e_tables", torch.cat([W["cb2.ac_tables"].float()] + [W[f"cb45.{i}.table"].float()[None] for i in range(4)], 0))
    wr.add("pad_emb", W["text_emb.weight"][mc["pad_row"]].float())
    wr.add("absent", W["absent"].float())
    for n in ("cb0_proj", "cb1_proj", "head_c1"):
        wr.add(n, W[n + ".weight"].float())
    wr.add("phase_emb", W["phase_emb.weight"].float())
    wr.add("readout_norm", W["readout_norm.weight"].float())
    for name, prefix, *_ in lv:
        wr.add(f"{name}.g_norm", W[prefix + "g_norm.weight"].float())
    wr.add("cond_row.in_norm", W["cond_row.in_norm.weight"].float())
    wr.add("cond_row.frame_emb", W["cond_row.frame_emb.weight"].float())
    wr.add("lat_mean", torch.tensor(norm["mean"], dtype=torch.float32))
    # t_mlp(timestep_embedding(tau_i)), tau_i = i / steps: computed as FlowHead.forward does (shape [1], float32)
    t_mlp = torch.nn.Sequential(torch.nn.Linear(256, mc["head_width"]), torch.nn.SiLU(),
                                torch.nn.Linear(mc["head_width"], mc["head_width"]))
    t_mlp.load_state_dict({k: W["head.t_mlp." + k] for k in ("0.weight", "0.bias", "2.weight", "2.bias")})
    ts = [i / steps for i in range(steps + 1)]
    with torch.no_grad():
        tm = torch.cat([t_mlp(timestep_embedding(torch.full((1,), ts[i]))) for i in range(steps)], 0)
    wr.add("flow.tm", tm.float())
    for n in ("side_proj", "fb_proj", "cond_in"):
        lin(wr, n, n)
    for name, *_ in lv:
        for part in ("r_cur", "r_prev", "head_g", "head_s"):
            lin(wr, f"{name}.{part}", f"{name}.{part}")
    for i in range(mc["head_prev_codes"]):
        lin(wr, f"head_prev.{i}", f"head_prev.{i}")
    lin(wr, "cond_row.in_proj", "cond_row.in_proj")
    lin(wr, "cond_row.out_proj", "cond_row.out_proj")
    for n in ("in_proj", "cond_proj", "out", "final_ada"):
        lin(wr, f"flow.{n}", f"flow.{n}")
    for i in range(mc["head_blocks"]):
        for part in ("ada", "fc1", "fc2"):
            lin(wr, f"flow.blocks.{i}.{part}", f"flow.blocks.{i}.{part}")
    wr.save(path)


def export_adapter(pkg, out, linears="", precision="f32", keep_f32=(), flow_steps=(16, 12, 8, 6, 4), threads=2):
    """Write the engine files of the adapter package `pkg` into `out`; returns a description (kinds of the linears)."""
    torch.set_num_threads(threads)
    pkg, out = Path(pkg), Path(out)
    cfg, W = load_package(pkg)
    mc = cfg["model"]
    lmap = linear_map(mc)
    prequant = None
    if linears:
        load_linears = ttlm.lite()[3]
        prequant, meta = load_linears(linears, "cpu")
        unknown = sorted(set(prequant) - set(lmap))
        assert not unknown, f"{linears} holds linears this adapter does not have: {unknown[:5]}"
        print(f"--linears {linears}: {len(prequant)} linears, plan {meta.get('plan')!r}")
    keep = tuple(keep_f32)
    lin = Linears(W, lmap, precision, prequant, keep)
    out.mkdir(parents=True, exist_ok=True)
    sampler = json.loads((pkg / "sampler.json").read_text())
    stack_file(out / "trunk.bin", W, mc, lin, "trunk", "layers.", mc["n_layers"], mc["ffn"], "final_norm.weight",
               "cb1_head")
    for name, prefix, depth, ffn, hp, nk in levels(mc):
        stack_file(out / f"{name}.bin", W, mc, lin, name, prefix + "blocks.", depth, ffn, prefix + nk, f"{name}.head")
    stack_file(out / "cond.bin", W, mc, lin, "cond_row", "cond_row.blocks.", mc["cond_depth"], mc["ffn"],
               "cond_row.out_norm.weight", None)
    misc_file(out / "misc.bin", W, mc, lin, pkg, sampler)
    if flow_steps:
        from . import export_flow_tm
        export_flow_tm.write(out / "flow_tm.bin", export_flow_tm.time_tables(pkg, list(flow_steps)))
    if prequant is not None:
        assert lin.used == {n for n in prequant if not lin.kept(n)}, sorted(set(prequant) - lin.used)
    return {"precision": precision, "keep_f32": list(keep), "kinds": dict(sorted(lin.stats.items())),
            "n_linears": len(lmap)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", required=True, help="the adapter package folder (adapter/, sampler.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", default="f32", choices=["f32", "q8"])
    ap.add_argument("--linears", default="", help="lite-format file of pre-quantized linears (DirectModel names)")
    ap.add_argument("--keep-f32", default="", help="comma-separated name patterns (fnmatch) kept dense fp32 from the "
                    "package even when quantized otherwise")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--info", default="", help="write the description of the export (JSON) to this file")
    ap.add_argument("--flow-steps-list", default="16,12,8,6,4", help="other flow-head step counts whose time tables go to "
                    "OUT/flow_tm.bin (export_flow_tm.py); '' writes none")
    a = ap.parse_args(argv)
    info = export_adapter(a.pkg, a.out, a.linears, a.precision, tuple(p for p in a.keep_f32.split(",") if p),
                          tuple(int(v) for v in a.flow_steps_list.split(",") if v), a.threads)
    print(json.dumps(info))
    if a.info:
        Path(a.info).write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
