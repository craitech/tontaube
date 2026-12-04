"""Encode the preset voices (the server's voices/manifest.json) into `.voice.bin` files for the Turbo CPU engine.

  python -m turbo.export voices --voices-dir voices --out cpu/voices [--seconds 10] [--only NAME ...]

Every reference file is encoded exactly as the GPU server encodes a voice reference for the streaming model
(tontaube/direct/stream.py encode_voice: DualCodec 12hz_v1 CB0 + CB1 codes and raw VibeVoice latents of the first
`seconds` seconds, cut to whole 0.4 s units), with the same encoders the server loads on a GPU (DualCodec in fp16 with
W2V-BERT, VibeVoice's acoustic tokenizer with LITE_VIBEVOICE_QUANT, the serving default). So `<name>.voice.bin` holds
the `voice_tokens` (rows 0 and 1) and `voice_latents` the GPU server derives from the same file. Needs a CUDA GPU and the
pinned DualCodec / W2V-BERT / VibeVoice snapshots (tontaube.model_sources downloads them, or DUALCODEC_MODEL_PATH,
W2VBERT_MODEL_PATH, VIBEVOICE_MODEL_PATH point at local copies).

Also writes OUT/manifest.json: for each voice its language / style (from voices/manifest.json), the file name and
the number of code frames.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import make_voice


def load_encoders():
    """(dc_inference, vv_tokenizer, revisions) as the server's lite backend loads them for voice encoding."""
    from tontaube.codec.w2v import truncate_semantic_model
    from tontaube.config import DUALCODEC_MODEL_TYPE, ServerConfig
    from tontaube.model_sources import (DEFAULT_DUALCODEC_REVISION, DEFAULT_VIBEVOICE_REVISION,
                                        DEFAULT_W2VBERT_REVISION, resolve_runtime_model_paths)
    from tontaube.utils import get_dc_inference
    from tontaube.vibevoice_utils import load_vibevoice_tokenizer

    if not torch.cuda.is_available():
        raise SystemExit("the preset voices are encoded on a GPU (as the GPU server does): no CUDA device")
    cfg = ServerConfig()
    paths = resolve_runtime_model_paths(True)
    dc = get_dc_inference(paths.dualcodec, paths.w2vbert, DUALCODEC_MODEL_TYPE)
    dc.model = dc.model.to(torch.float16)
    sm = dc.semantic_cfg.get("semantic_model")
    if sm is not None:
        dc.semantic_cfg["semantic_model"] = sm.to(torch.float16)
    truncate_semantic_model(dc)     # drops the W2V-BERT layers DualCodec never reads (same output)
    vv = load_vibevoice_tokenizer(paths.vibevoice, cpu_quant=cfg.lite_vibevoice_quant,
                                  gpu_quant=cfg.lite_vibevoice_quant)
    revisions = {"dualcodec": DEFAULT_DUALCODEC_REVISION, "w2v-bert-2.0": DEFAULT_W2VBERT_REVISION,
                 "VibeVoice-1.5B": DEFAULT_VIBEVOICE_REVISION, "vibevoice_quant": cfg.lite_vibevoice_quant,
                 "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    return dc, vv, revisions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voices-dir", required=True, help="the folder with manifest.json and samples/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=10.0, help="reference seconds (STREAM_MODEL_PROMPT_SECONDS)")
    ap.add_argument("--only", nargs="*", default=[], help="voice names (without extension)")
    a = ap.parse_args(argv)
    from tontaube.direct.stream import encode_voice

    root, out = Path(a.voices_dir), Path(a.out)
    manifest = json.loads((root / "manifest.json").read_text())["voices"]
    dc, vv, revisions = load_encoders()
    tts = SimpleNamespace(dc_inference=dc, vv_tokenizer=vv, config=SimpleNamespace(stream_model_voice_empty_cache=False))
    out.mkdir(parents=True, exist_ok=True)
    entries = {}
    for fname in sorted(manifest):
        name = Path(fname).stem
        if a.only and name not in a.only:
            continue
        codes, latents = encode_voice(tts, str(root / "samples" / fname), a.seconds)
        make_voice.write_voice(codes, latents, out / f"{name}.voice.bin")
        meta = {k: v for k, v in manifest[fname].items() if k in ("language", "style")}
        entries[name] = {**meta, "file": f"{name}.voice.bin", "code_frames": int(codes.shape[0])}
    (out / "manifest.json").write_text(json.dumps({"version": 1, "reference_seconds": a.seconds, "voices": entries},
                                                  indent=1, sort_keys=True) + "\n")
    print(json.dumps(revisions), file=sys.stderr)
    print(f"{len(entries)} voices -> {out}")


if __name__ == "__main__":
    main()
