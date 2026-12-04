"""Cost of the 48 kHz upsampler over HTTP: first-audio delay (TTFA) and speed (x real time) of /stream at 24 and 48 kHz.

    bench_upsampler.py --url http://127.0.0.1:8080 --out FILE.json [--rates 24000,48000] [--texts medium,long] [--mode fast]
                       [--warm 1] [--reps 5] [--controls '{"rate": 1}']
Per rate and text: `warm` unscored requests (seed 999), then `reps` one at a time (seeds 1000..), pcm16. TTFA = request sent until the first audio
event; wall = until the stream's end; RTF = wall / audio seconds, x real time = 1 / RTF; p50 per metric. Texts: scripts/speed_5090/texts_bench.py.
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "speed_5090"))
from texts_bench import LONG_EN, MEDIUM_EN  # noqa: E402

TEXTS = {"medium": MEDIUM_EN, "long": LONG_EN}


def one(client, url, text, seed, rate, mode, controls):
    body = {"text": text, "seed": seed, "format": "pcm16", "start_mode": mode, "sample_rate": rate, **({"controls": controls} if controls else {})}
    t0, first, samples, got_rate = time.perf_counter(), None, 0, None
    with client.stream("POST", url + "/stream", json=body, timeout=900) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.read()[:300]!r}")
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            e = json.loads(line[6:])
            if e.get("audio_b64"):
                if first is None:
                    first = time.perf_counter() - t0
                samples += len(base64.b64decode(e["audio_b64"])) // 2
                got_rate = e["sample_rate"]
    wall = time.perf_counter() - t0
    audio = samples / got_rate
    return {"ttfa_ms": 1e3 * first, "wall_s": wall, "audio_s": audio, "rtf": wall / audio, "xrt": audio / wall, "sample_rate": got_rate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080"), ap.add_argument("--out", required=True)
    ap.add_argument("--rates", default="24000,48000"), ap.add_argument("--texts", default="medium,long")
    ap.add_argument("--mode", default="fast"), ap.add_argument("--warm", type=int, default=1), ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--controls", type=json.loads, default=None)
    a = ap.parse_args()
    result = {}
    with httpx.Client() as client:
        for name in a.texts.split(","):
            for rate in map(int, a.rates.split(",")):
                for i in range(a.warm):
                    one(client, a.url, TEXTS[name], 999 + i, rate, a.mode, a.controls)
                runs = [one(client, a.url, TEXTS[name], 1000 + i, rate, a.mode, a.controls) for i in range(a.reps)]
                p50 = {k: float(np.percentile([r[k] for r in runs], 50)) for k in ("ttfa_ms", "wall_s", "audio_s", "rtf", "xrt")}
                result[f"{name}@{rate}"] = {"p50": p50, "runs": runs}
                print(f"{name:6s} {rate} Hz {a.mode}: TTFA p50 {p50['ttfa_ms']:.0f} ms | RTF p50 {p50['rtf']:.3f} ({p50['xrt']:.2f}x real time) | audio {p50['audio_s']:.1f} s", flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
