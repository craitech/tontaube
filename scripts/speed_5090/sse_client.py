"""HTTP /stream client for the speed bench and the serving checks (one request, or many at once).

Metrics: TTFA = time to the first audio bytes; time to first sound (TTFS) = the first 10 ms
window at or above -40 dBFS RMS (Artificial Analysis rule; threshold and window are parameters, the earlier rule was
-50 dBFS / 20 ms), the later of (arrival of the SSE event that holds it) and (TTFA + its position in the decoded
stream); RTF = wall / audio seconds. Stream format: "pcm16" (raw int16 24 kHz, the decoded audio itself, no codec delay)
or "mp3" (the default; the codec's own start delay of about 46 ms is in TTFS, as for a real player, and the decoded
duration includes the encoder's padding of about 50 ms).
"""
import base64, http.client, io, json, time
from urllib.parse import urlparse

import numpy as np
import soundfile as sf

MODEL = "TontaubeV1.1-turbo"
SILENCE_DB = -40.0        # default threshold, dBFS RMS (earlier rule: -50)
WINDOW_MS = 10.0          # default window (earlier rule: 20)
OLD_DB, OLD_MS = -50.0, 20.0


PCM_RATE = 24000
FORMAT = "mp3"            # set per run (bench_http.py --format); body_for sends it for pcm16


def _decode(data):
    if FORMAT == "pcm16":
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768, PCM_RATE
    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    return (audio if audio.ndim == 1 else audio.mean(-1)), rate


def _decoded_s(data):
    """Seconds a prefix of the stream decodes to (0 when libsndfile cannot open it: a one-frame prefix)."""
    if FORMAT == "pcm16":
        return len(data) // 2 / PCM_RATE
    try:
        audio, rate = _decode(data)
        return len(audio) / rate
    except Exception:                              # noqa
        return 0.0


def first_sound_ms(events, threshold_db=None, window_ms=None):
    """events: [(arrival s, audio bytes)]. Returns (ttfs ms or None, position of the first sound in the stream in s)."""
    threshold_db = SILENCE_DB if threshold_db is None else threshold_db
    window_ms = WINDOW_MS if window_ms is None else window_ms
    try:
        audio, rate = _decode(b"".join(d for _, d in events))
        frame = round(window_ms / 1e3 * rate)
        hop = max(1, frame // 2)
        view = np.lib.stride_tricks.sliding_window_view(audio, frame)[::hop]
        rms = np.sqrt(np.mean(view ** 2, axis=1))
        active = np.nonzero(rms >= 10 ** (threshold_db / 20))[0]
        if not len(active):
            return None, None
        at = active[0] * hop / rate
        for k in range(1, len(events) + 1):       # the first event whose audio reaches the sound
            if k == len(events) or _decoded_s(b"".join(d for _, d in events[:k])) > at:
                return 1e3 * max(events[k - 1][0], events[0][0] + at), at
    except Exception as exc:                       # noqa
        print("first sound not measured:", repr(exc)[:200], flush=True)
    return None, None


def request(url, body, keep_audio=False, timeout=900, threshold_db=None, window_ms=None, keep_events=False):
    """POST /stream; returns a dict of metrics (status 200) or {"status": code, "body": text}."""
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    t0 = time.perf_counter()
    conn.request("POST", "/stream", json.dumps(body), {"content-type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        return {"status": resp.status, "body": resp.read().decode()[:400]}
    events, error = [], None
    for line in resp:
        if not line.startswith(b"data: "):
            continue
        event = json.loads(line[6:])
        if event.get("audio_b64"):
            events.append((time.perf_counter() - t0, base64.b64decode(event["audio_b64"])))
        error = event.get("error", error)
        if event.get("done"):
            break
    t_end = time.perf_counter()
    total = t_end - t0
    conn.close()
    out = {"status": 200, "error": error, "events": len(events), "total_s": total, "t_end": t_end,
           "ttfa_ms": 1e3 * events[0][0] if events else None}
    if events:
        audio, rate = _decode(b"".join(d for _, d in events))
        out["audio_s"] = len(audio) / rate
        out["rtf"] = total / out["audio_s"]
        out["xrt"] = out["audio_s"] / total
        out["ttfs_ms"], out["sound_at_s"] = first_sound_ms(events, threshold_db, window_ms)
        out["ttfs_ms_old"], _ = first_sound_ms(events, OLD_DB, OLD_MS)       # earlier rule, for comparison
        out["chars"] = len(body["text"])
        out["chars_per_s"] = out["chars"] / total                            # input characters / total wall time
        if keep_events:
            out["event_t_s"] = [t for t, _ in events]
            out["stream_bytes"] = b"".join(d for _, d in events)
        if keep_audio:
            out["pcm"], out["rate"] = audio, rate
    return out


def body_for(text, language="english", seed=1, start_mode=None, **extra):
    body = {"text": text, "language": language, "tag": "conversational", "model": MODEL, "seed": seed}
    if start_mode:
        body["start_mode"] = start_mode
    body["format"] = FORMAT          # /stream's default is pcm16; the format is always named
    body.update(extra)
    return body
