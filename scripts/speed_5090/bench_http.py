"""Speed bench of the streaming model over HTTP (POST /stream), client on the server's machine.

    bench_http.py --tag int4 --out DIR [--url ...] [--reps 20] [--warm 2] [--modes natural,fast]
                  [--texts short,medium,long,medium_de] [--concurrent 8 --rounds 3 --mode fast --throughput-only]
Per cell (start_mode x text): `warm` unscored requests, then `reps` requests one at a time (seeds 1000..), each with
TTFA, time to first sound (TTFS), wall, audio seconds, RTF (= wall / audio), x-realtime (= 1/RTF); p50 / p90 per metric.
Records uptime load and the GPU's compute processes per cell. Throughput: N concurrent requests of the long text,
aggregate = sum of audio seconds / wall of the round (all start together, wall to the last end).
"""
import argparse, json, os, subprocess, sys, threading, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sse_client
from sse_client import body_for, request
from texts_bench import LONG_EN, MEDIUM_DE, MEDIUM_EN, SHORT_EN

TEXTS = {"short": (SHORT_EN, "english"), "medium": (MEDIUM_EN, "english"), "long": (LONG_EN, "english"),
         "medium_de": (MEDIUM_DE, "german")}
METRICS = ("ttfa_ms", "ttfs_ms", "ttfs_ms_old", "total_s", "audio_s", "rtf", "xrt", "chars_per_s")
SOUND = {"threshold_db": None, "window_ms": None, "audio_dir": None}   # set from the command line


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def load():
    return float(open("/proc/loadavg").read().split()[0])


def gpu_apps():
    return [l for l in sh("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader").splitlines() if l]


def pct(values, q):
    values = [v for v in values if v is not None]
    return float(np.percentile(values, q)) if values else None


def summarize(runs):
    out = {"n": len(runs)}
    for m in METRICS:
        v = [r[m] for r in runs if r.get(m) is not None]
        out[m] = {"p50": pct(v, 50), "p90": pct(v, 90), "min": min(v) if v else None, "max": max(v) if v else None,
                  "mean": float(np.mean(v)) if v else None, "n": len(v)}
    out["xrt"]["p10"] = pct([r["xrt"] for r in runs], 10)       # the slow end
    out["xrt_of_p50_rtf"] = 1 / out["rtf"]["p50"] if out["rtf"]["p50"] else None
    return out


def cell(url, mode, name, reps, warm):
    text, language = TEXTS[name]
    for i in range(warm):
        request(url, body_for(text, language, 900 + i, mode))
    pre = {"load": load(), "gpu_apps": gpu_apps()}
    runs = []
    for i in range(reps):
        r = request(url, body_for(text, language, 1000 + i, mode), keep_events=bool(SOUND["audio_dir"]),
                    threshold_db=SOUND["threshold_db"], window_ms=SOUND["window_ms"])
        if r["status"] != 200 or r.get("error"):
            print("FAILED", mode, name, i, r, flush=True)
            continue
        run = {k: r[k] for k in ("ttfa_ms", "ttfs_ms", "ttfs_ms_old", "total_s", "audio_s", "rtf", "xrt", "events", "sound_at_s", "chars_per_s")}
        if SOUND["audio_dir"]:       # the received stream per request: recompute first sound later with any rule
            d = Path(SOUND["audio_dir"]); d.mkdir(parents=True, exist_ok=True)
            stem = f"{mode}_{name}_{i:02d}"
            if sse_client.FORMAT == "mp3":            # raw PCM is not kept (about 1.5 MB per request)
                (d / f"{stem}.mp3").write_bytes(r["stream_bytes"])
            (d / f"{stem}.json").write_text(json.dumps({"event_arrival_s": r["event_t_s"], "ttfa_ms": r["ttfa_ms"], "total_s": r["total_s"], "chars": r["chars"]}))
            run["audio_file"] = f"{stem}.mp3" if sse_client.FORMAT == "mp3" else None
        runs.append(run)
    post = {"load": load()}
    s = summarize(runs)
    print(f"{mode:8s} {name:10s} chars/s p50 {s['chars_per_s']['p50']:.0f} | TTFA p50 {s['ttfa_ms']['p50']:.0f} p90 {s['ttfa_ms']['p90']:.0f} ms | TTFS p50 "
          f"{s['ttfs_ms']['p50']:.0f} p90 {s['ttfs_ms']['p90']:.0f} | wall {s['total_s']['p50']:.2f} s audio "
          f"{s['audio_s']['p50']:.1f} s | RTF p50 {s['rtf']['p50']:.4f} ({s['xrt']['p50']:.1f}x) | load {pre['load']:.2f}"
          f" gpu apps {len(pre['gpu_apps'])}", flush=True)
    return {"mode": mode, "text": name, "chars": len(text), "language": language, "summary": s, "runs": runs,
            "uptime_load_before": pre["load"], "uptime_load_after": post["load"], "gpu_compute_apps_before": pre["gpu_apps"]}


def throughput(url, n, rounds, mode, warm=1):
    res = []
    for rnd in range(warm + rounds):
        results = [None] * n
        barrier = threading.Barrier(n + 1)

        def worker(i):
            barrier.wait()
            results[i] = request(url, body_for(LONG_EN, "english", 5000 + 100 * rnd + i, mode),
                                 threshold_db=SOUND["threshold_db"], window_ms=SOUND["window_ms"])

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        load_before = load()
        barrier.wait()
        t0 = time.perf_counter()
        for t in threads:
            t.join()
        bad = [r for r in results if r["status"] != 200 or r.get("error")]
        if bad:
            print("FAILED", bad[:2], flush=True)
            continue
        wall = max(r["t_end"] for r in results) - t0
        audio = sum(r["audio_s"] for r in results)
        item = {"round": rnd, "warmup": rnd < warm, "wall_s": wall, "audio_s": audio, "aggregate_audio_s_per_s": audio / wall,
                "per_request_ttfa_ms_p50": pct([r["ttfa_ms"] for r in results], 50),
                "per_request_ttfa_ms_max": max(r["ttfa_ms"] for r in results),
                "per_request_ttfs_ms_p50": pct([r["ttfs_ms"] for r in results], 50),
                "per_request_total_s_p50": pct([r["total_s"] for r in results], 50),
                "per_request_total_s_max": max(r["total_s"] for r in results), "load": load_before}
        res.append(item)
        print(f"{n} concurrent {mode} round {rnd}{' (warm-up)' if rnd < warm else ''}: wall {wall:.2f} s, audio {audio:.0f} s, "
              f"aggregate {audio / wall:.1f} audio s per wall s, per-request TTFA p50 {item['per_request_ttfa_ms_p50']:.0f} "
              f"max {item['per_request_ttfa_ms_max']:.0f} ms, done p50 {item['per_request_total_s_p50']:.1f} max "
              f"{item['per_request_total_s_max']:.1f} s", flush=True)
    scored = [r["aggregate_audio_s_per_s"] for r in res if not r["warmup"]]
    return {"n": n, "mode": mode, "rounds": res, "aggregate_audio_s_per_s_p50": pct(scored, 50),
            "aggregate_audio_s_per_s_min": min(scored) if scored else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--modes", default="natural,fast")
    ap.add_argument("--texts", default="short,medium,long,medium_de")
    ap.add_argument("--concurrent", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--mode", default="fast")
    ap.add_argument("--throughput-only", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--format", default="mp3", choices=("mp3", "pcm16"), help="/stream output format (pcm16: raw 24 kHz int16)")
    ap.add_argument("--sound-db", type=float, default=None, help="first-sound threshold dBFS RMS (default -40; earlier rule -50)")
    ap.add_argument("--sound-ms", type=float, default=None, help="first-sound window ms (default 10; earlier rule 20)")
    ap.add_argument("--audio-dir", default=None, help="save every received stream (mp3 + event arrival times); default OUT/audio_TAG")
    a = ap.parse_args()
    sse_client.FORMAT = a.format
    SOUND.update(threshold_db=a.sound_db, window_ms=a.sound_ms, audio_dir=a.audio_dir or str(Path(a.out) / f"audio_{a.tag}"))
    out = {"tag": a.tag, "format": a.format, "note": a.note, "started": time.strftime("%FT%T%z"), "reps": a.reps, "warm": a.warm, "cells": []}
    if not a.throughput_only:
        for mode in a.modes.split(","):
            for name in a.texts.split(","):
                out["cells"].append(cell(a.url, mode, name, a.reps, a.warm))
    if a.concurrent:
        out["throughput"] = throughput(a.url, a.concurrent, a.rounds, a.mode)
    out["finished"] = time.strftime("%FT%T%z")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"bench_{a.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print("written", path, flush=True)


if __name__ == "__main__":
    main()
