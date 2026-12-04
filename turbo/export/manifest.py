"""cpu/export.json: what the exported files were made from and what they are (no timestamps, no host paths).

  python -m turbo.export manifest --cpu DIR --int4-snapshot SNAPSHOT_DIR --int4-revision REV --pkg PKG \\
      --cb0-info cb0.info.json --adapter-info adapter.info.json [--voices-info voices.info.json] [--commit COMMIT]

Records the Hugging Face revision and the checksums of every input file, the exporter's commit, the library versions,
and the size and SHA-256 of every file under DIR (the weights of cb0.bin, adapter/ and voices/).
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", required=True, help="the cpu/ folder (cb0.bin, adapter/, voices/)")
    ap.add_argument("--int4-snapshot", required=True)
    ap.add_argument("--int4-revision", required=True)
    ap.add_argument("--pkg", required=True, help="the adapter package folder (the Turbo repository's root)")
    ap.add_argument("--linears", default="adapter_int4.safetensors", help="the int4 file, relative to --pkg")
    ap.add_argument("--cb0-info", required=True)
    ap.add_argument("--adapter-info", required=True)
    ap.add_argument("--voices-info", default="")
    ap.add_argument("--commit", default="")
    a = ap.parse_args(argv)
    import numpy
    import torch

    cpu, snap, pkg = Path(a.cpu), Path(a.int4_snapshot), Path(a.pkg)
    cb0_files = ["cb0/model.safetensors", "cb0/config.json", "cb0/tokenizer.json", "cb0/tokenizer_config.json",
                 "cb0/controls.json", "int4/bundle.json", "int4/cb0.safetensors"]
    cfg = json.loads((pkg / "adapter" / "config.json").read_text())
    adapter_files = {f["path"]: f["sha256"] for f in cfg["files"]}
    adapter_files["adapter/config.json"] = sha256(pkg / "adapter" / "config.json")
    adapter_files["adapter/latent_norm.json"] = sha256(pkg / "adapter" / "latent_norm.json")
    adapter_files["sampler.json"] = sha256(pkg / "sampler.json")
    adapter_files = {(k if "/" in k or k == "sampler.json" else "adapter/" + k): v for k, v in adapter_files.items()}
    out = {
        "format": "tontaube-turbo-cpu-export 1",
        "exporter": {"repository": "craitech/tontaube", "commit": a.commit or None, "module": "turbo.export",
                     "torch": torch.__version__.split("+")[0], "numpy": numpy.__version__},
        "sources": {
            "cb0": {"repository": "TontaubeAI/TontaubeV1.1-int4", "revision": a.int4_revision,
                    "sha256": {f: sha256(snap / f) for f in cb0_files}},
            "adapter": {"repository": "TontaubeAI/TontaubeV1.1-Turbo", "step": cfg.get("step"),
                        "int4_file": {a.linears: sha256(pkg / a.linears)}, "sha256": dict(sorted(adapter_files.items()))},
        },
        "cb0": json.loads(Path(a.cb0_info).read_text()),
        "adapter": json.loads(Path(a.adapter_info).read_text()),
    }
    if a.voices_info:
        out["voices"] = json.loads(Path(a.voices_info).read_text())
    out["files"] = {str(p.relative_to(cpu)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                    for p in sorted(cpu.rglob("*")) if p.is_file() and p.name not in ("export.json", "README.md")}
    (cpu / "export.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{cpu / 'export.json'}: {len(out['files'])} files")


if __name__ == "__main__":
    main()
