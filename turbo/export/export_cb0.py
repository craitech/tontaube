"""Export the CB0 model of the TontaubeV1.1 int4 release for the Turbo CPU engine, with everything its C++ front end
reads (CPU only; no network).

  python -m turbo.export cb0 --release SNAPSHOT_DIR --out cb0.bin [--control-rows all|fast]

cb0.bin (TTLM, turbo/engine/tt_engine.cpp `File`):
  cfg, cfg_f, L{i}.* (norms, q4 / q8 linears), norm, fc1, fc2    the engine's Model, as lm/export_lm.py writes it: the
                    release's GPTQ int4 linears (int4 g64; layers.27.down, the head int8 g128) through the server's
                    CpuLinear (the CPU lite engine's own layouts, same codes)
  embed.text [R, 2048] fp32, embed.text_ids [R] int32            the text rows the server keeps (text_token_rows: the
                    allowed characters, structural tokens, every header), exact (bf16 -> fp32)
  embed.audio [3 + 16384, 2048] int8, embed.audio_scale [3 + 16384] fp32   rows of ids 151670.. (EOS, text marker,
                    audio marker, the 16384 CB0 codes), int8 per row as the server's plan "embed=int8" makes them
                    (tontaube/lite/weights.load_codebook_weights); a row is code * scale
                    The rows run on to the highest id of any control token (see "Control rows" below).
  frontend [B] uint8                                              a text table (format below) with the token ids,
                    headers, character table, text-cleaning map and the server's sampling settings for CB0

The frontend table, one record per line, fields separated by single spaces (all numbers decimal):
  id NAME ID                 pad, dc (code 0), eos, text_marker, audio_marker, im_start, im_end, gpu_vocab_start
  cfg NAME VALUE             rope_offset (chunk_realign_offset), max_pos (max_position_embeddings), max_chars (one
                             chunk, MAX_TEXT_CHARS_PER_CHUNK), voice_cap (prompt_max_tokens_per_cb[0]), n_local
  sample NAME VALUE          temperature, top_p, top_k, frequency_penalty, min_tokens (cb0_min_tokens),
                             max_new_tokens, silence_code (SILENCE_TOKEN_ID), force_first_silence
  bias LOCAL VALUE           logit bias of a local id (EOS: cb0_eos_logit_bias; collapse / ordinary silence codes)
  stop LOCAL                 stop ids (EOS, audio marker; the final segment's set)
  header LANGUAGE TAG IDS..  tokenize_text("<|im_start|>LANGUAGE : TAG<|im_end|>\\n"): the header, ending in the '\\n'
  alias NAME LANGUAGE        LANGUAGE_ALIASES
  char CP ID                 a character the models read (ALLOWED_CHARS) and its row: char_token_id
  map CP CP..                a code point clean_text rewrites (NFC, CHAR_MAP, compatibility form, accents stripped,
                             transliteration) and what it becomes; a code point in neither table is dropped
  nfc A B C                  canonical composition of base A + combining mark B (NFC), for decomposed input
  header_fastest LANGUAGE TAG IDS..   the header with the fast start mode's slider tokens (FAST_START_CONTROLS; the
                             engine calls that start mode "fastest")

Control rows. The style sliders are control tokens `<|ctrl_NAME_NN|>` (controls.json of the CB0 model; ids above the
audio codes, 180345 to 180378 in the release). Their embedding rows sit in the same table as the audio codes, so the
engine reads a slider token of any request header from `embed.audio` (row = id - gpu_vocab_start). `--control-rows all`
(default) exports the rows up to the highest id of ANY token of controls.json, so every slider can be set on the CPU;
`--control-rows fast` stops at the rows the fast start mode's header needs (the earlier export; kept to reproduce it).
"""
import argparse
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import ttlm  # noqa: E402


def write_model(wr, model):
    cfg = model.cfg
    wr.add("cfg", np.array([cfg.hidden, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.intermediate,
                            model.n_local], dtype=np.int32))
    wr.add("cfg_f", np.array([cfg.rms_eps, cfg.rope_theta], dtype=np.float32))
    kinds = {}

    def lin(name, L):
        assert L.kind in ("q4", "q8"), (name, L.kind)
        wr.add(name + ".codes", L.codes)
        wr.add(name + ".scales", L.scales)
        wr.add(name + ".mins", L.mins)
        if L.bias is not None:
            wr.add(name + ".bias", L.bias.float())
        kinds[L.kind] = kinds.get(L.kind, 0) + 1

    for i, L in enumerate(model.layers):
        for n in ("in_norm", "post_norm", "q_norm", "k_norm"):
            wr.add(f"L{i}.{n}", L[n].float())
        for n in ("qkv", "o", "gate_up", "down"):
            lin(f"L{i}.{n}", L[n])
    wr.add("norm", model.norm.float())
    lin("fc1", model.fc1)
    lin("fc2", model.fc2)
    return kinds


def frontend_table(tok, cfg_dir, model, sc):
    from tontaube.config import (COLLAPSE_SILENCE_TOKEN_IDS, FAST_START_CONTROLS, MAX_TEXT_CHARS_PER_CHUNK,
                                 ORDINARY_SILENCE_TOKEN_IDS, SEMANTIC_VOCAB_SIZE, SILENCE_TOKEN_ID,
                                 build_system_prompt)
    from tontaube.controls import ControlCatalog, render_system_tag
    from tontaube.model.text_vocab import ALLOWED_CHARS, char_token_id, clean_text
    from tontaube.utils import tokenize_text
    from tontaube.voice_catalog import LANGUAGE_ALIASES, SUPPORTED_VOICE_STYLES

    lay = model.cfg.layout
    lines = ["tontaube-cb0-frontend 1"]
    ids = {"pad": lay.pad_token_id, "dc": lay.dc_base_id, "eos": lay.eos_id, "text_marker": lay.text_marker_id,
           "audio_marker": lay.audio_marker_id, "im_start": tok.convert_tokens_to_ids("<|im_start|>"),
           "im_end": tok.convert_tokens_to_ids("<|im_end|>"), "gpu_vocab_start": model.cfg.gpu_vocab_start}
    lines += [f"id {k} {v}" for k, v in ids.items()]
    vp_cap = sc.prompt_max_tokens_per_cb[0] if sc.prompt_max_tokens_per_cb else sc.prompt_max_tokens
    cfgs = {"rope_offset": lay.chunk_realign_offset, "max_pos": model.cfg.max_position_embeddings,
            "max_chars": MAX_TEXT_CHARS_PER_CHUNK, "voice_cap": vp_cap, "n_local": model.n_local}
    lines += [f"cfg {k} {v}" for k, v in cfgs.items()]
    if sc.cb0_boundary_tokens:
        raise SystemExit("CB0_BOUNDARY_TOKENS is on in this environment: the engine builds the legacy window only")
    samp = {"temperature": sc.temperature, "top_p": sc.top_p, "top_k": sc.top_k,
            "frequency_penalty": sc.frequency_penalty, "min_tokens": sc.cb0_min_tokens,
            "max_new_tokens": sc.max_new_tokens, "silence_code": SILENCE_TOKEN_ID,
            "force_first_silence": int(sc.force_first_silence)}
    lines += [f"sample {k} {v!r}" if isinstance(v, float) else f"sample {k} {v}" for k, v in samp.items()]
    # tontaube/inference.py _generate_semantic_segment, attempt 1: logit_bias and stop ids of the final segment
    eos_local, marker_local = SEMANTIC_VOCAB_SIZE, SEMANTIC_VOCAB_SIZE + 1
    assert model.local_ids[eos_local] == lay.eos_id and model.local_ids[marker_local] == lay.audio_marker_id
    bias = {eos_local: sc.cb0_eos_logit_bias}
    for sid in COLLAPSE_SILENCE_TOKEN_IDS:
        bias[sid] = bias.get(sid, 0.0) + sc.cb0_silence_logit_bias
    for sid in ORDINARY_SILENCE_TOKEN_IDS:
        bias[sid] = bias.get(sid, 0.0) + sc.cb0_ordinary_silence_logit_bias
    lines += [f"bias {k} {v!r}" for k, v in sorted(bias.items())]
    lines += [f"stop {eos_local}", f"stop {marker_local}"]
    cat = ControlCatalog.load(str(cfg_dir))
    if cat is None:
        raise SystemExit(f"no controls.json in {cfg_dir}: the header of start mode fastest cannot be made")
    fastest_ctl = cat.render(dict(FAST_START_CONTROLS))
    print("fast start controls:", FAST_START_CONTROLS, "->", fastest_ctl, flush=True)
    for language in sorted(set(LANGUAGE_ALIASES.values())):
        for style in SUPPORTED_VOICE_STYLES:
            h = tokenize_text(f"<|im_start|>{build_system_prompt(language, style)}<|im_end|>\n", tok)
            lines.append(f"header {language} {style} " + " ".join(map(str, h)))
            if fastest_ctl is not None:  # the fast start mode (the engine's "fastest"): the header with its slider tokens (tontaube/direct/stream.py)
                tag = render_system_tag(build_system_prompt(language, style), fastest_ctl)
                lines.append(f"header_fastest {language} {style} " + " ".join(map(str, tokenize_text(tag, tok))))
    lines += [f"alias {k} {v}" for k, v in sorted(LANGUAGE_ALIASES.items())]
    chars = sorted(ALLOWED_CHARS)
    for ch in chars:
        lines.append(f"char {ord(ch)} {char_token_id(tok, ch)}")
    n_map = 0
    for cp in range(0x110000):
        if 0xD800 <= cp < 0xE000:
            continue
        ch = chr(cp)
        if ch in ALLOWED_CHARS:
            continue
        out = clean_text(ch)
        if out:
            lines.append(f"map {cp} " + " ".join(str(ord(c)) for c in out))
            n_map += 1
    n_nfc = 0
    for a in range(0x20, 0x2000):
        for b in range(0x300, 0x370):
            c = unicodedata.normalize("NFC", chr(a) + chr(b))
            if len(c) == 1:
                lines.append(f"nfc {a} {b} {ord(c)}")
                n_nfc += 1
    print(f"frontend: {len(chars)} characters, {n_map} mapped code points, {n_nfc} compositions, "
          f"{sum(1 for x in lines if x.startswith('header'))} headers", flush=True)
    return "\n".join(lines) + "\n"


def export_cb0(release, out, control_rows="all", threads=2):
    """Write cb0.bin from the TontaubeV1.1-int4 snapshot folder `release` (cb0/, int4/); returns a description."""
    assert control_rows in ("all", "fast"), control_rows
    torch.set_num_threads(threads)
    from tontaube.config import FAST_START_CONTROLS, ServerConfig
    from tontaube.controls import ControlCatalog, render_system_tag
    from tontaube.lite.cpu.model import CpuCodebookModel
    from tontaube.lite.plans import parse_plan
    from tontaube.lite.weights import LazyWeights, load_bundle
    from tontaube.model.text_vocab import text_token_rows
    from tontaube.utils import load_tokenizer
    from tontaube.utils import tokenize_text

    t0 = time.time()
    rel = Path(release)
    cb0 = rel / "cb0"
    tok = load_tokenizer(str(cb0))
    rows = text_token_rows(tok)
    # as tontaube/lite/cpu/engine.build_cpu_engines builds the server's CB0 model from the release (bundle = int4/)
    prequant, plan = load_bundle(rel / "int4", 0, cb0, torch.device("cpu"))
    print("plan", plan, flush=True)
    model = CpuCodebookModel(str(cb0), 0, parse_plan(plan), max_len=16,
                             weights=LazyWeights(cb0 / "model.safetensors", mmap=True), prequant=prequant,
                             text_rows=rows)
    sc = ServerConfig()
    wr = ttlm.Writer()
    kinds = write_model(wr, model)
    # embedding rows: text (compact table, server order) and audio (int8 per row)
    start = model.cfg.gpu_vocab_start
    idx = model.text_index
    text_ids = [r for r in rows if r < start]
    assert idx is not None and [int(idx[r]) for r in text_ids] == list(range(len(text_ids)))
    wr.add("embed.text", model.embed_cpu.float())
    wr.add("embed.text_ids", np.asarray(text_ids, np.int32))
    if model.embed_audio_scale is None:
        raise SystemExit("this release's plan keeps the embedding in bf16: the engine reads int8 rows only")
    lay = model.cfg.layout
    n_codes = lay.dc_base_id - start + 16384
    # Control tokens (ids above the audio codes, still inside the release's audio_weight rows). The fast start mode's
    # header needs the rows up to its slider token (the earlier export stopped there); every slider of controls.json
    # needs the rows up to the highest control id.
    cat = ControlCatalog.load(str(cb0))
    ctrl_ids, fast_ids = {}, []
    if cat is not None:
        cat.check_tokenizer(tok)
        ctrl_ids = {t: tok.convert_tokens_to_ids(t) for t in sorted(cat.all_tokens)}
        fast_ids = [i for i in tokenize_text(render_system_tag("x", cat.render(dict(FAST_START_CONTROLS))), tok)
                    if i >= start]
    n_fast = max([n_codes] + [i - start + 1 for i in fast_ids])
    n_all = max([n_fast] + [i - start + 1 for i in ctrl_ids.values()])
    n_audio = n_all if control_rows == "all" else n_fast
    assert n_audio <= model.embed_audio.shape[0], (n_audio, model.embed_audio.shape)
    print(f"audio rows: codes {n_codes}, fast start header {n_fast}, all control tokens {n_all} -> exported {n_audio}",
          flush=True)
    wr.add("embed.audio", model.embed_audio[:n_audio].to(torch.int8))
    wr.add("embed.audio_scale", model.embed_audio_scale[:n_audio].reshape(-1).float())
    fe = frontend_table(tok, cb0, model, sc)
    wr.add("frontend", np.frombuffer(fe.encode("utf-8"), np.uint8))
    wr.save(out)
    info = {"linears": dict(sorted(kinds.items())), "text_rows": len(text_ids), "audio_rows": n_audio,
            "audio_rows_codes_and_markers": n_codes, "audio_rows_fast_start_header": n_fast,
            "audio_rows_all_controls": n_all, "gpu_vocab_start": start,
            "control_token_ids": [min(ctrl_ids.values()), max(ctrl_ids.values())] if ctrl_ids else None,
            "control_tokens": len(ctrl_ids), "control_rows": control_rows}
    print(json.dumps(info), f"{time.time() - t0:.0f} s", flush=True)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--release", default=os.environ.get("MODEL_PATH_INT4"),
                    help="TontaubeV1.1-int4 snapshot folder (default: $MODEL_PATH_INT4)")
    ap.add_argument("--control-rows", default="all", choices=["all", "fast"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--info", default="", help="write the description of the export (JSON) to this file")
    a = ap.parse_args(argv)
    if not a.release:
        raise SystemExit("--release (or MODEL_PATH_INT4)")
    info = export_cb0(a.release, a.out, a.control_rows, a.threads)
    if a.info:
        Path(a.info).write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
