"""Exact parity test of the streaming model's per-segment adapter restart (STREAM_MODEL_SEGMENT_RESET).

Needs a GPU and the server's models:

    export TTS_BACKEND=lite LITE_QUANT=auto MODEL_PATH=<CB0 model> STREAM_MODEL_PATH=<package> [STREAM_MODEL_QUANT=<int4 file>]
    python scripts/segment_reset_parity.py run --out DIR            # restarts as configured (default on), then the check
    STREAM_MODEL_SEGMENT_RESET=0 python scripts/segment_reset_parity.py run --out DIR0 --no-replay
    python scripts/segment_reset_parity.py compare DIR0 BASEDIR     # BASEDIR: the same run on the earlier code

run: eight multi-segment requests (English and German paragraphs of 900 characters, start modes natural and fast,
one voice with prompt, seeds) through TTSEngine.generate_streaming in process, the real streaming path. Per request it
records the CB0 codes and the CB0 states handed to the adapter (DirectStream.feed), the segment boundaries (the
producer's DirectStream.segment_boundary calls), the lead latents handed in and every emitted latent (on_latent, with
its global index), the voice prompt it was given. It then recomputes the latents offline, on a second DirectModel
(batch 1, one slot, the same package, quantization and sampler) with the offline replay algorithm below with the boundary rounded UP (--reset-round up): a fresh stream (the prompt's
prefix, frame 0) at every r_k = ceil(b_k / 5) * 5, b_k the cumulative codes after segment k - 1; stream k - 1 runs its
frames up to and including r_k (every latent t < 3 r_k / 5), NoiseSource t_abs0 = 3 r_k / 5; the lead belongs to
stream 0. The recorded and the recomputed latents must be bit-identical; max |diff| is reported per request, plus the
same replay without restarts (it must differ: the restarts do something) and the number of reset log lines.

compare: the latents of two run directories (the same requests, the same seeds): equal CB0 codes -> bit-identical
latents expected. With STREAM_MODEL_SEGMENT_RESET=0 against the earlier code.

Exit status 0 only when every request passes.
"""
import argparse
import asyncio
import copy
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("TONTAUBE_ROOT") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(ROOT))

VOICE = "Marcus.mp3"               # voices/samples/: the one voice with prompt of every request

EN1 = ("Out of Time's Abyss By Edgar Rice Burroughs Chapter I This is the tale of Bradley after he left Fort Dinosaur "
       "upon the west coast of the great lake that is in the center of the island. Upon the fourth day of September "
       "nineteen sixteen, he set out with four companions, Sinclair, Brady, James, and Tippet to search along the base "
       "of the barrier cliffs, for a point at which they might be scaled. Through the heavy Caspakian air, beneath the "
       "swollen sun, the five men marched northwest from Fort Dinosaur, now waist deep in lush, jungle grasses starred "
       "with myriad gorgeous blooms, now across open meadow land and parklike expanses and again plunging into dense "
       "forests of eucalyptus and acacia and giant arboreous ferns with feathered fronds waving gently a hundred feet "
       "above their heads. About them upon the ground, among the trees and in the air over them moved and swung and "
       "soared the countless forms of Caspak's teeming life.")
EN2 = ("It was during the morning of July sixth, two thousand one hundred and thirty seven that we entered the mouth of "
       "the Thames to the best of my knowledge, the first Western keel to cut those historic waters for two hundred and "
       "twenty-one years. But where were the tugs and the lighters and the barges, the lightships and the buoys, and "
       "all those countless attributes which went to make up the myriad life of the ancient Thames? Gone! All gone! "
       "Only silence and desolation reigned where once the commerce of the world had centered. I could not help but "
       "compare this once great water way with the waters about our New York, or Rio, or San Diego, or Valparaiso. They "
       "had become what they are today during the two centuries of the profound peace which we of the navy have been "
       "prone to deplore. And what, during this same period, had shorn the waters of the Thames of their pristine "
       "grandeur? Militarist that I am, I could find but a single word of explanation - war!")
DE1 = ("Der Mörder. Ein junger Mann, Doktor beider Rechte, ohne seinen Beruf auszuüben, elternlos, in behaglichen "
       "Umständen lebend, als liebenswürdiger Gesellschafter wohlgelitten, stand nun seit mehr als einem Jahre in "
       "Beziehungen zu einem Mädchen geringerer Abkunft, das, ohne Verwandtschaft gleich ihm, keinerlei Rücksichten auf "
       "die Meinung der Welt zu nehmen genötigt war. Gleich zu Beginn der Bekanntschaft, weniger aus Güte oder "
       "Leidenschaft als aus dem Bedürfnis, sich seines neuen Glückes auf möglichst ungestörte Weise zu erfreuen, hatte "
       "Alfred die Geliebte veranlasst, ihre Stellung als Korrespondentin in einem ansehnlichen Wiener Warenhause "
       "aufzugeben. Doch nachdem er sich längere Zeit hindurch, von ihrer dankbaren Zärtlichkeit umschmeichelt, im "
       "bequemsten Genusse gemeinsamer Freiheit wohler befunden hatte als in irgendeinem früheren Verhältnis.")
DE2 = ("Wie viel davon noch blieb, will ich nicht versuchen zu enträtseln oder zu beschreiben. Doch war nicht alles "
       "geschwunden. Im tiefsten Schlummer, nein, im Delirium, nein, in Ohnmacht und Betäubung, nein, im Tode, nein, "
       "selbst im Grabe ist nicht alles Bewusstsein geschwunden, sonst gebe es keine Unsterblichkeit. Aus dem tiefsten "
       "Schlummer erwachend zerreißen wir das Spinngewebe eines Traumes, aber eine Sekunde später, so zart ist das "
       "Gewebe oft, wissen wir schon nicht mehr, dass wir geträumt. Bei dem Erwachen aus einer Ohnmacht gibt es zwei "
       "Stadien, zuerst das Gefühl geistigen oder seelischen, dann das Bewusstsein körperlichen Daseins. Es ist "
       "wahrscheinlich, dass wir, falls es uns gelänge, im zweiten Zustand die Eindrücke des Ersten zurückzurufen, "
       "diese Eindrücke vollfinden, von Erinnerungen aus dem Abgrund des Jenseits. Und dieser Abgrund ist was? Wie "
       "sollen wir seine Schatten von denen des Grabes unterscheiden?")

# id, text, language, start mode, seed. The first fast request of the voice records its lead latents, the later ones are
# given them (STREAM_MODEL_LEAD_CACHE): both ways of starting a stream are in the set.
REQUESTS = [
    ("en_natural_a", EN1, "english", "natural", 11),
    ("de_natural_a", DE1, "german", "natural", 12),
    ("en_fast_a", EN1, "english", "fast", 13),
    ("de_fast_a", DE1, "german", "fast", 14),
    ("en_fast_b", EN2, "english", "fast", 15),
    ("de_natural_b", DE2, "german", "natural", 16),
    ("en_natural_b", EN2, "english", "natural", 17),
    ("de_fast_b", DE2, "german", "fast", 18),
]


def starts_from_bounds(bounds: list[int], n_codes: int, round_up: bool = True) -> list[int]:
    """The global code frames at which adapter streams start: 0 and every segment boundary (cumulative codes b) rounded
    up (down) to a multiple of 5; a start at or after the last code is none (the replay's filter)."""
    rounded = [(-(-b // 5) if round_up else b // 5) * 5 for b in bounds]
    return sorted({0, *(r for r in rounded if 0 < r < n_codes)})


def replay(model, norm, prefix, prompt_frames, seed, codes, states, starts, lead):
    """The offline replay loop, one slot, batch 1: {global latent index: raw latent float32 [64]}.
    codes[g]: int or None (frame absent), states[g]: the CB0 state handed to the adapter at frame g."""
    import torch

    from tontaube.direct import framing

    sm, mean = model.sampler, torch.from_numpy(norm.mean)
    K = len(codes)
    n_lat = framing.n_latents(K)
    out = {}
    with torch.inference_mode():
        for k, r in enumerate(starts):
            end_lat = 3 * starts[k + 1] // 5 if k + 1 < len(starts) else n_lat           # latents this stream keeps
            end_frame = framing.readout_pos(end_lat - 1) + 1 if end_lat > 0 else 0       # global frames it runs
            t0 = 3 * r // 5
            model.open_slot(0, prefix)
            noise = framing.NoiseSource(seed, sm.steps, sm.fresh_noise, t_abs0=t0)
            for s in range(end_frame - r):
                g = r + s
                ok = g < K and codes[g] is not None
                t = model.control(0, 0, s, prompt_frames, codes[g] if ok else None)
                given = k == 0 and lead is not None and t is not None and t < lead.shape[0]
                flow = t is not None and not given
                model.step(1, s >= 1, flow, [states[g] if ok else None], [noise.block(t)] if flow else None)
                if given:
                    model._last[0].copy_(lead[t])
                if flow:
                    own = model._lat[:1].cpu()
                    model.synchronized()
                    out[t0 + t] = (own * norm.scale + mean)[0]
        torch.cuda.current_stream(model.device).synchronize()
        model.synchronized()
    return out


class _Reset(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record):
        message = record.getMessage()
        if "Stream segment reset" in message:
            self.lines.append(message)


async def run(a):
    import torch

    from tontaube.config import BUNDLED_VOICE_PATH, STREAM_MODEL_NAME
    from tontaube.direct import framing, load_engine
    from tontaube.direct import stream as direct_stream
    from tontaube.inference import get_engine, unload_engine
    from tontaube.main import _prepare_raw_text, _split_with_controls
    from tontaube.text import sanitize_text_for_tts

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    handler = _Reset()
    from tontaube.logging_utils import get_logger

    log = get_logger("stream-model")                      # the engine's restart lines
    log.addHandler(handler)
    if log.getEffectiveLevel() > logging.INFO:
        log.setLevel(logging.INFO)
    tts = await get_engine()
    cfg = tts.config
    reset_on = bool(getattr(cfg, "stream_model_segment_reset", False))
    print(f"[parity] STREAM_MODEL_SEGMENT_RESET: {'on' if reset_on else 'off (or not in this code)'}; package "
          f"{Path(cfg.stream_model_path).name}; quant {Path(cfg.stream_model_quant).name}", flush=True)
    direct = tts.stream_model
    current = {"rec": None}
    open_stream = direct.open

    def open_recorded(prefix, seed, on_latent, on_done, **kw):
        r = current["rec"]
        if r is None:
            return open_stream(prefix, seed, on_latent, on_done, **kw)
        r.update(seed=int(seed), prefix=prefix, lead=kw.get("lead"))

        def on_latent_rec(t, raw):
            r["lat"].append((int(t), raw.clone()))
            on_latent(t, raw)
        stream = open_stream(prefix, seed, on_latent_rec, on_done, **kw)
        feed, boundary = stream.feed, getattr(stream, "segment_boundary", None)

        def feed_rec(code, state):
            r["codes"].append(None if state is None else int(code))
            r["states"].append(state)
            feed(code, state)
        stream.feed = feed_rec
        if boundary is not None:
            def boundary_rec(segment):
                r["bounds"].append(int(stream.n_codes))        # b_k: all codes of the segments before this one
                boundary(segment)
            stream.segment_boundary = boundary_rec
        return stream
    direct.open = open_recorded
    encode_voice = direct_stream.encode_voice
    voices: dict = {}

    def encode_recorded(tts_, path, seconds):
        codes, latents = encode_voice(tts_, path, seconds)
        voices[path] = (codes, latents)
        return codes, latents
    direct_stream.encode_voice = encode_recorded

    voice_path = str(BUNDLED_VOICE_PATH / "samples" / VOICE)
    wanted = [r for r in REQUESTS if not a.only or r[0] in a.only.split(",")]
    records = []
    for rid, text, language, mode, seed in wanted:
        pieces, _ = _split_with_controls(sanitize_text_for_tts(_prepare_raw_text(text)), None, digit_weight=1,
                                         chunk_scales=None)
        rec = {"id": rid, "mode": mode, "seed": seed, "codes": [], "states": [], "bounds": [], "lat": [],
               "pieces": pieces, "chars": len(text), "lead": None}
        timings, chunks, current["rec"] = [], [], rec
        handler.lines.clear()
        t0 = time.time()
        try:
            async for chunk in tts.generate_streaming(
                    text=pieces, seed=seed, language=language, tag="audiobook", voice_path=voice_path, timings=timings,
                    model=STREAM_MODEL_NAME, streaming_initial_seconds=None, start_mode=mode):
                chunks.append(chunk)
        finally:
            current["rec"] = None
        rec["seg_code_s"] = [float(t[2]) for t in timings if t[0] == "segment"]
        rec["n_segments"] = len(rec["seg_code_s"])
        rec["reset_log"] = list(handler.lines)
        rec["audio_s"] = sum(c.shape[-1] for c in chunks) / 24000
        print(f"[parity] {rid}: {len(rec['codes'])} codes, {rec['n_segments']} segments (boundaries {rec['bounds']}), "
              f"{len(rec['lat'])} latents, {len(handler.lines)} reset log lines, {time.time() - t0:.1f} s", flush=True)
        records.append(rec)
    if voices:
        (voice_codes, voice_latents), = voices.values()       # the one voice (its path as the server resolved it)
    else:                                                     # already cached by the server (the default voice): encode again;
        voice_codes, voice_latents = encode_voice(tts, voice_path, cfg.stream_model_prompt_seconds)  # the prefix check below
                                                              # shows it is the same input

    # --- save: codes, states, boundaries, latents of every request (torch files)
    for rec in records:
        ref = next(s for s in rec["states"] if s is not None)
        torch.save({
            "id": rec["id"], "mode": rec["mode"], "seed": rec["seed"], "chars": rec["chars"], "pieces": rec["pieces"],
            "codes": rec["codes"], "bounds": rec["bounds"], "seg_code_s": rec["seg_code_s"],
            "states": torch.stack([s if s is not None else torch.zeros_like(ref) for s in rec["states"]]).cpu(),
            "lat_t": [t for t, _ in rec["lat"]],
            "lat": torch.stack([x for _, x in rec["lat"]]) if rec["lat"] else torch.zeros(0, 64),
            "lead": None if rec["lead"] is None else rec["lead"].cpu(), "reset_log": rec["reset_log"],
            "reset_on": reset_on,
        }, out / f"{rec['id']}.pt")
    if a.no_replay:
        unload_engine()
        print(f"[parity] {len(records)} requests recorded in {out}", flush=True)
        return 0

    # --- the offline replay, round up, on a model of its own
    cfg2 = copy.copy(cfg)
    cfg2.stream_model_max_streams, cfg2.stream_model_batch = 1, 1
    eng2 = load_engine(cfg2)
    model, norm = eng2.model, eng2.norm
    P = int(voice_codes.shape[0])
    with torch.inference_mode():
        prefix = model.build_prefix(torch.from_numpy(voice_codes).long(), torch.from_numpy(norm.normalise(voice_latents)))
    live_prefix = records[0]["prefix"][0]
    prefix_equal = bool(torch.equal(prefix.cpu(), live_prefix.cpu()))
    print(f"[parity] voice prefix rebuilt offline equals the live one: {prefix_equal}", flush=True)
    ok_all, report = prefix_equal, []
    for rec in records:
        codes, states = rec["codes"], rec["states"]
        K = len(codes)
        bounds = rec["bounds"]
        starts = starts_from_bounds(bounds, K, round_up=True)
        n_lat = framing.n_latents(K)
        # boundaries the producer registered must be the timing events' cumulative code counts
        want_b = [int(round(s * 12.5)) for s in rec["seg_code_s"][:-1]]
        bounds_ok = (bounds == want_b) if reset_on else True
        lead = rec["lead"]
        k_lead = 0 if lead is None else int(lead.shape[0])
        offline = replay(model, norm, prefix, P, rec["seed"], codes, states, starts, lead)
        live = {t: x for t, x in rec["lat"]}
        order_ok = [t for t, _ in rec["lat"]] == list(range(k_lead, n_lat))
        keys_ok = sorted(offline) == sorted(live)
        diffs = [float((offline[t] - live[t]).abs().max()) for t in sorted(live) if t in offline]
        max_diff = max(diffs) if diffs else float("nan")
        identical = keys_ok and order_ok and max_diff == 0.0
        # the same without restarts: must differ from the emitted latents when a restart was configured
        plain = replay(model, norm, prefix, P, rec["seed"], codes, states, [0], lead)
        plain_diff = max((float((plain[t] - live[t]).abs().max()) for t in live if t in plain), default=0.0)
        n_resets = len(starts) - 1
        log_ok = len(rec["reset_log"]) == (n_resets if reset_on else 0)
        passed = identical and bounds_ok and log_ok and (plain_diff > 0 if (reset_on and n_resets) else True)
        ok_all &= passed
        entry = {"id": rec["id"], "mode": rec["mode"], "codes": K, "segments": rec["n_segments"], "starts": starts,
                 "latents": len(live), "lead_latents": k_lead, "max_abs_diff": max_diff, "bit_identical": identical,
                 "latent_index_order_ok": order_ok, "bounds_match_timings": bounds_ok, "reset_log_lines": len(rec["reset_log"]),
                 "diff_vs_no_restart_replay": plain_diff, "pass": passed}
        report.append(entry)
        print(f"[parity] {rec['id']:13s} codes {K:4d} segments {rec['n_segments']} resets {n_resets} starts {starts} "
              f"lat {len(live)} (lead {k_lead}) max|diff| {max_diff:.3g} identical {identical} "
              f"vs-no-restart {plain_diff:.3g} log {len(rec['reset_log'])} -> {'PASS' if passed else 'FAIL'}", flush=True)
    (out / "parity.json").write_text(json.dumps({"reset_on": reset_on, "prefix_equal": prefix_equal, "requests": report,
                                                  "pass": bool(ok_all)}, indent=1))
    eng2.shutdown()
    unload_engine()
    print(f"[parity] {'ALL PASS' if ok_all else 'FAILED'}: {sum(e['pass'] for e in report)}/{len(report)} requests; "
          f"max |diff| over all {max((e['max_abs_diff'] for e in report), default=float('nan')):.3g}", flush=True)
    return 0 if ok_all else 1


def compare(a):
    import torch

    ok_all, n = True, 0
    for f in sorted(Path(a.dir_a).glob("*.pt")):
        g = Path(a.dir_b) / f.name
        if not g.exists():
            continue
        x, y = torch.load(f), torch.load(g)
        same_codes = x["codes"] == y["codes"]
        same_lat = same_codes and x["lat_t"] == y["lat_t"] and torch.equal(x["lat"], y["lat"])
        diff = float((x["lat"] - y["lat"]).abs().max()) if same_codes and x["lat"].shape == y["lat"].shape else float("nan")
        ok = same_codes and same_lat
        ok_all &= ok
        n += 1
        print(f"[compare] {f.stem:13s} codes equal {same_codes} ({len(x['codes'])}), latents {tuple(x['lat'].shape)} "
              f"bit-identical {same_lat}, max|diff| {diff:.3g} -> {'PASS' if ok else 'FAIL'}", flush=True)
        if a.prefix and same_codes and x["reset_on"] != y["reset_on"]:       # a restart run against a continuous one
            r1 = x["bounds"][0] if x["bounds"] else None
            if r1 is not None:
                r = -(-r1 // 5) * 5
                m = 3 * r // 5
                head = torch.equal(x["lat"][:m - (x["lead"].shape[0] if x["lead"] is not None else 0)],
                                   y["lat"][:m - (y["lead"].shape[0] if y["lead"] is not None else 0)])
                print(f"[compare]   latents before the first restart (t < {m}) identical: {head}", flush=True)
    print(f"[compare] {n} requests, {'ALL PASS' if ok_all and n else 'FAILED'}", flush=True)
    return 0 if ok_all and n else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--only", default="", help="comma list of request ids")
    r.add_argument("--no-replay", action="store_true", help="record only (for compare)")
    c = sub.add_parser("compare")
    c.add_argument("dir_a")
    c.add_argument("dir_b")
    c.add_argument("--prefix", action="store_true", help="also the latents before the first restart")
    a = ap.parse_args()
    if a.cmd == "compare":
        sys.exit(compare(a))
    sys.exit(asyncio.run(run(a)))


if __name__ == "__main__":
    main()
