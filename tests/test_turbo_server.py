"""TontaubeV1.1 Turbo on the CPU in the server (TTS_MODEL=turbo, LITE_DEVICE=cpu): TurboCpuEngine (tontaube/turbo_cpu.py) behind
/predict, /stream, /ws/stream and /v1/audio/speech, with stub engines that speak like turbo.cpu.engine.Engine (133 ms pieces of
float32 samples at 24 kHz, one request at a time, cancel by closing the stream). No weights, no native library.

Also the settings of `--model turbo` (config, CLI, preflight, the GPU side's package download)."""
import asyncio
import base64
import json
import os
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

import tontaube.main as app_main
from tontaube import turbo_cpu
from tontaube.flash import EngineBusy, UnsupportedOption
from tontaube.turbo_cpu import TurboCpuEngine

try:
    from tontaube.opus_stream import OpusStreamEncoder
except Exception:                                       # no Opus library (libopus)
    OpusStreamEncoder = None
needs_opus = pytest.mark.skipif(OpusStreamEncoder is None, reason="no Opus library (libopus)")

SR = 24000
PIECE = 3200            # one latent: 133 ms
FRAME = 480             # 20 ms


class FakeTurbo:
    """Speaks like turbo.cpu.engine.Engine: stream() yields PIECE-sample pieces (the first one shorter, as after the lead trim),
    the last one partial; closing the generator is the cancel. `gate`: an Event the stream waits for before its first piece."""

    sample_rate = SR
    weights = SimpleNamespace(voice_names=lambda: ["Juri", "Marcus", "Nora"])      # the presets of the engine's weights

    def __init__(self, pieces=6, tail=77, gate=None, fail=False, threads=(6, 2, 4), upsampler=False):
        self.pieces, self.tail, self.gate, self.fail, self.upsampler = pieces, tail, gate, fail, upsampler
        self.calls, self.cancels, self.closed, self.running = [], 0, 0, 0
        self.stats = {"audio_s": 0.0, "kernel": "avx2", "ttfa_ms": 1.0}
        self.info = {"rate": SR, "threads_cb0": threads[0], "threads_adapter": threads[1], "threads_decoder": threads[2]}
        self._cancel = threading.Event()
        self.started = threading.Event()

    def cancel(self):
        self.cancels += 1
        self._cancel.set()

    def close(self):
        self.closed += 1

    def audio(self, seed):
        rng = np.random.default_rng(seed)
        return [rng.uniform(-0.5, 0.5, PIECE - 100 if i == 0 else PIECE).astype(np.float32) for i in range(self.pieces)] + \
               ([rng.uniform(-0.5, 0.5, self.tail).astype(np.float32)] if self.tail else [])

    def header_ids(self, language="english", tag="conversational", controls=()):
        """The table's header (stub: 1, 2 and the closing <|im_end|> and newline) with the slider ids in front of the closing one."""
        return [1, 2, *controls, 151645, 198]

    def voice(self, voice=None, *, tokens=None, latents=None):
        return SimpleNamespace(tokens=tokens, latents=latents)

    def stream(self, text, voice=None, mode="natural", seed=0, language="english", tag="conversational", first_segment="full", header_ids=None,
               sample_rate=SR):
        self.calls.append({"text": text, "voice": voice, "mode": mode, "seed": seed, "language": language, "tag": tag,
                           "first_segment": first_segment, **({"header_ids": header_ids} if header_ids is not None else {}),
                           **({"sample_rate": sample_rate} if sample_rate != SR else {})})
        self._cancel.clear()
        self.started.set()
        try:
            if self.gate is not None:
                while not self.gate.wait(0.01):
                    if self._cancel.is_set():
                        return
            for i, piece in enumerate(self.audio(seed)):
                if self._cancel.is_set():
                    return
                if self.fail and i == 2:
                    raise ValueError("unsupported language / tag: english : audiobook")
                time.sleep(0.001)
                yield np.repeat(piece, 2) if sample_rate == 2 * SR else piece       # the upsampler's pieces: twice the samples
            self.stats = {**self.stats, "audio_s": sum(len(p) for p in self.audio(seed)) / SR}
        finally:
            self.closed += 1


async def _collect(engine, text="Hello.", **kwargs):
    return [piece async for piece in engine.generate_streaming(text, **kwargs)]


@pytest.fixture
def turbo_engine():
    made = []

    def make(*fakes, max_queue=8):
        made.append(TurboCpuEngine(list(fakes), max_queue=max_queue))
        return made[-1]

    yield make
    for engine in made:
        engine.shutdown()


# --------------------------------------------------------------------------------------------- the engine adapter
@pytest.mark.asyncio
async def test_pieces_are_whole_20_ms_frames_except_the_last(turbo_engine):
    fake = FakeTurbo(pieces=6, tail=77)
    pieces = await _collect(turbo_engine(fake), seed=5)
    assert all(len(p) % FRAME == 0 for p in pieces[:-1]) and len(pieces[-1]) % FRAME == (77 + 6 * PIECE - 100) % FRAME
    assert np.array_equal(np.concatenate(pieces), np.concatenate(fake.audio(5)))      # nothing lost, nothing added
    assert all(len(p) for p in pieces)


@pytest.mark.asyncio
async def test_generate_is_the_stream_collected_and_the_modes_map_to_the_engine(turbo_engine):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    audio = await engine.generate("Hello.", seed=3, start_mode="fast", first_segment="short", language="german", tag="agentic")
    assert np.array_equal(audio, np.concatenate(fake.audio(3)))
    await _collect(engine, seed=4)
    assert fake.calls[0] == {"text": "Hello.", "voice": None, "mode": "fast", "seed": 3, "language": "german", "tag": "agentic",
                             "first_segment": "short"}
    assert fake.calls[1]["mode"] == "natural" and fake.calls[1]["first_segment"] == "full"     # the API's fast is the engine's fastest


@pytest.mark.asyncio
async def test_a_text_in_segments_is_one_segment_per_line(turbo_engine):
    fake = FakeTurbo()
    await _collect(turbo_engine(fake), text=["One.", "Two."])
    assert fake.calls[0]["text"] == "One.\nTwo."


@pytest.mark.asyncio
async def test_without_a_seed_each_request_draws_its_own(turbo_engine):
    fake = FakeTurbo(pieces=1, tail=0)
    engine = turbo_engine(fake)
    await _collect(engine)
    await _collect(engine)
    assert fake.calls[0]["seed"] != fake.calls[1]["seed"]


@pytest.mark.asyncio
async def test_unsupported_modes_are_refused_before_anything_starts(turbo_engine):
    engine = turbo_engine(FakeTurbo())
    with pytest.raises(UnsupportedOption):
        engine.generate_streaming("Hi.", start_mode="fastest")
    with pytest.raises(UnsupportedOption, match="needs the start mode fast"):
        engine.generate_streaming("Hi.", start_mode="natural", first_segment="short")


@pytest.mark.asyncio
async def test_requests_queue_for_the_engine_and_the_queue_is_bounded(turbo_engine):
    gate = threading.Event()
    fake = FakeTurbo(gate=gate)
    engine = turbo_engine(fake, max_queue=1)
    first = engine.generate_streaming("One.", seed=1)           # runs (blocked in the engine)
    assert await asyncio.to_thread(fake.started.wait, 5)
    second = engine.generate_streaming("Two.", seed=2)          # waits
    with pytest.raises(EngineBusy, match="STREAM_MODEL_CPU_QUEUE=1"):
        engine.generate_streaming("Three.", seed=3)             # the queue of one is full
    gate.set()
    out_first = [p async for p in first]
    out_second = [p async for p in second]
    assert np.array_equal(np.concatenate(out_first), np.concatenate(fake.audio(1)))
    assert np.array_equal(np.concatenate(out_second), np.concatenate(fake.audio(2)))
    assert [c["text"] for c in fake.calls] == ["One.", "Two."]  # in arrival order
    assert len(await _collect(engine, seed=4))                  # and the queue is free again


@pytest.mark.asyncio
async def test_two_engines_serve_two_requests_at_once(turbo_engine):
    gate = threading.Event()
    a, b = FakeTurbo(gate=gate), FakeTurbo(gate=gate)
    engine = turbo_engine(a, b, max_queue=0)
    one, two = engine.generate_streaming("One.", seed=1), engine.generate_streaming("Two.", seed=2)
    assert await asyncio.to_thread(a.started.wait, 5) and await asyncio.to_thread(b.started.wait, 5)
    with pytest.raises(EngineBusy):
        engine.generate_streaming("Three.")
    gate.set()
    assert len([p async for p in one]) and len([p async for p in two])


@pytest.mark.asyncio
async def test_leaving_the_stream_cancels_the_engine_at_once(turbo_engine):
    gate = threading.Event()
    fake = FakeTurbo(gate=gate)
    engine = turbo_engine(fake)
    pieces = engine.generate_streaming("Hello.")
    assert await asyncio.to_thread(fake.started.wait, 5)
    await pieces.aclose()                                       # the client left before the first piece
    deadline = time.time() + 5
    while fake.closed < 1 and time.time() < deadline:
        await asyncio.sleep(0.01)
    assert fake.cancels >= 1 and fake.closed == 1
    gate.set()
    assert len(await _collect(engine, seed=1))                  # the engine took the next request


@pytest.mark.asyncio
async def test_an_engine_failure_reaches_the_stream_and_the_engine_stays(turbo_engine):
    fake = FakeTurbo(fail=True)
    engine = turbo_engine(fake)
    with pytest.raises(ValueError, match="unsupported language"):
        await _collect(engine)
    fake.fail = False
    assert len(await _collect(engine, seed=2))


@pytest.mark.asyncio
async def test_shutdown_closes_the_engines(turbo_engine):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    await _collect(engine)
    engine.shutdown()
    assert fake.closed >= 1 and not engine.engines
    with pytest.raises(EngineBusy, match="shutting down"):
        engine.generate_streaming("Hi.")


def test_settings_of_the_engines(monkeypatch):
    for name in ("STREAM_MODEL_ENGINES", "STREAM_MODEL_CPU_QUEUE"):
        monkeypatch.delenv(name, raising=False)
    assert turbo_cpu.engine_count() == 1 and turbo_cpu.queue_limit() == 8
    monkeypatch.setenv("STREAM_MODEL_ENGINES", "2")
    monkeypatch.setenv("STREAM_MODEL_CPU_QUEUE", "0")
    assert turbo_cpu.engine_count() == 2 and turbo_cpu.queue_limit() == 0
    for bad in ("0", "x", "-1"):
        monkeypatch.setenv("STREAM_MODEL_ENGINES", bad)
        with pytest.raises(ValueError, match="STREAM_MODEL_ENGINES"):
            turbo_cpu.engine_count()
    monkeypatch.setenv("STREAM_MODEL_CPU_QUEUE", "-1")
    with pytest.raises(ValueError, match="STREAM_MODEL_CPU_QUEUE"):
        turbo_cpu.queue_limit()


def test_engines_share_the_cores_unless_the_threads_are_set(monkeypatch):
    from turbo.cpu import threads as T

    monkeypatch.delenv(T.ENV, raising=False)
    monkeypatch.setattr(T, "default_threads", lambda p=None: (6, 2, 4))
    assert turbo_cpu.engine_threads(1) is None and turbo_cpu.engine_threads(2) == (3, 1, 2) and turbo_cpu.engine_threads(4) == (1, 1, 1)
    monkeypatch.setenv(T.ENV, "4,2,2")
    assert turbo_cpu.engine_threads(2) is None                  # an explicit setting is per engine


@pytest.mark.asyncio
async def test_get_engine_builds_the_engines_once(monkeypatch):
    built = []
    monkeypatch.setenv("STREAM_MODEL_ENGINES", "2")
    monkeypatch.setattr(turbo_cpu, "build_engines", lambda n, upsampler=False: built.append((n, upsampler)) or [FakeTurbo() for _ in range(n)])
    monkeypatch.setattr(turbo_cpu, "_engine", None)
    monkeypatch.delenv("STREAM_MODEL_UPSAMPLER", raising=False)
    engine = await turbo_cpu.get_engine()
    try:
        assert built == [(2, False)] and len(engine.engines) == 2 and await turbo_cpu.get_engine() is engine
    finally:
        turbo_cpu.unload_engine()
    assert turbo_cpu._engine is None


# ----------------------------------------------------------------------------------------------------- the routes
class _Writer:
    chunks: list = []

    def __init__(self, sample_rate, bitrate=64):
        _Writer.chunks, _Writer.rate = [], sample_rate

    def write_chunk(self, audio):
        _Writer.chunks.append(np.asarray(audio))
        return b"mp3"

    def close(self):
        return b""


def _app(monkeypatch, engine):
    async def get_engine():
        return engine

    monkeypatch.setattr(app_main, "TTS_MODEL", "turbo")
    monkeypatch.setattr(app_main, "LITE_ON_CPU", True)
    monkeypatch.setattr(app_main, "_get_engine", get_engine)
    monkeypatch.setattr(app_main, "_unload_engine", lambda: None)
    monkeypatch.setattr("tontaube.stream_writers.Mp3StreamWriter", _Writer)
    monkeypatch.delenv("STREAM_MODEL_START_MODE", raising=False)
    monkeypatch.delenv("STREAM_MODEL_FIRST_SEGMENT", raising=False)
    return app_main.create_app()


async def _request(monkeypatch, engine, method, path, body=None, headers=None, ready=True):
    application = _app(monkeypatch, engine)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://testserver") as client:
        def call():
            return client.get(path, headers=headers) if method == "get" else client.post(path, json=body, headers=headers)

        if not ready:
            return await call()
        async with application.router.lifespan_context(application):
            return await call()


async def _post(monkeypatch, engine, path, body, **kw):
    return await _request(monkeypatch, engine, "post", path, body, **kw)


def _events(response):
    return [json.loads(line[6:]) for line in response.text.split("\n\n") if line.startswith("data: ")]


def _pcm(events):
    blobs = [base64.b64decode(e["audio_b64"]) for e in events if e.get("audio_b64")]
    return np.frombuffer(b"".join(blobs), "<i2").astype(np.float32) / 32768


@pytest.mark.asyncio
async def test_stream_sends_pcm16_at_24_khz_named_in_every_event(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    response = await _post(monkeypatch, turbo_engine(fake), "/stream", {"text": "Hi.", "seed": 4})
    assert response.status_code == 200
    events = _events(response)
    assert events[-1] == {"done": True} and [e["index"] for e in events[:-1]] == list(range(len(events) - 1))
    assert all(e["sample_rate"] == SR and e["model"] == "TontaubeV1.1-turbo" for e in events[:-1])
    expected = np.concatenate(fake.audio(4))
    got = _pcm(events)
    assert len(got) == len(expected) and np.abs(got - expected).max() < 1 / 16000
    assert fake.calls[0]["mode"] == "natural" and fake.calls[0]["text"] == "Hi."     # the default start mode, the text as sent


@pytest.mark.asyncio
@pytest.mark.parametrize("start_mode, first_segment, want_mode, want_first", [
    ("natural", None, "natural", "full"),
    ("fast", None, "fast", "full"),
    ("fast", "short", "fast", "short"),
    ("fast", "full", "fast", "full"),
])
async def test_stream_start_modes_and_first_segment_reach_the_engine(turbo_engine, monkeypatch, start_mode, first_segment, want_mode, want_first):
    fake = FakeTurbo()
    body = {"text": "Hi.", "seed": 1, "start_mode": start_mode, **({"first_segment": first_segment} if first_segment else {})}
    assert (await _post(monkeypatch, turbo_engine(fake), "/stream", body)).status_code == 200
    assert (fake.calls[0]["mode"], fake.calls[0]["first_segment"]) == (want_mode, want_first)


@pytest.mark.asyncio
async def test_the_server_defaults_of_start_mode_and_first_segment_apply(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    monkeypatch.setenv("STREAM_MODEL_START_MODE", "fast")
    monkeypatch.setenv("STREAM_MODEL_FIRST_SEGMENT", "short")
    application = _app(monkeypatch, engine)
    monkeypatch.setenv("STREAM_MODEL_START_MODE", "fast")
    monkeypatch.setenv("STREAM_MODEL_FIRST_SEGMENT", "short")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://testserver") as client:
        async with application.router.lifespan_context(application):
            assert (await client.post("/stream", json={"text": "Hi.", "seed": 1})).status_code == 200          # fast + short by default
            assert (await client.post("/stream", json={"text": "Hi.", "seed": 1, "start_mode": "natural"})).status_code == 200
    assert [(c["mode"], c["first_segment"]) for c in fake.calls] == [("fast", "short"), ("natural", "full")]   # natural stays natural


@pytest.mark.asyncio
async def test_short_first_segment_with_natural_is_a_422(turbo_engine, monkeypatch):
    response = await _post(monkeypatch, turbo_engine(FakeTurbo()), "/stream", {"text": "Hi.", "start_mode": "natural", "first_segment": "short"})
    assert response.status_code == 422 and response.json()["code"] == "start_mode_conflict"


@pytest.mark.asyncio
async def test_mp3_stream_uses_the_engine_rate(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    response = await _post(monkeypatch, turbo_engine(fake), "/stream", {"text": "Hi.", "seed": 4, "format": "mp3"})
    assert response.status_code == 200 and _Writer.rate == SR
    assert np.array_equal(np.concatenate(_Writer.chunks), np.concatenate(fake.audio(4)))


@needs_opus
@pytest.mark.asyncio
async def test_opus_stream_is_framed_at_24_khz(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    response = await _post(monkeypatch, turbo_engine(fake), "/stream", {"text": "Hi.", "seed": 4, "format": "opus"})
    assert response.status_code == 200
    events = _events(response)
    frames = 0
    for event in events[:-1]:
        blob = base64.b64decode(event["audio_b64"])
        count, pos = struct.unpack_from("<H", blob)[0], 2
        for _ in range(count):
            size = struct.unpack_from("<H", blob, pos)[0]
            pos += 2 + size
        assert pos == len(blob)
        frames += count
    assert frames == -(-sum(len(p) for p in fake.audio(4)) // FRAME)


@needs_opus
def test_ws_stream_sends_opus_and_names_the_end(turbo_engine, monkeypatch):
    from fastapi.testclient import TestClient

    fake = FakeTurbo()
    with TestClient(_app(monkeypatch, turbo_engine(fake))) as client:
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json({"text": "Hi.", "seed": 2, "start_mode": "fast"})
            blobs = []
            while True:
                message = ws.receive()
                if message.get("bytes") is not None:
                    blobs.append(message["bytes"])
                else:
                    assert json.loads(message["text"]) == {"done": True}
                    break
    assert blobs and fake.calls[0]["mode"] == "fast"


def test_ws_stream_refuses_a_refused_field_and_48_khz(turbo_engine, monkeypatch):
    from fastapi.testclient import TestClient

    with TestClient(_app(monkeypatch, turbo_engine(FakeTurbo()))) as client:
        for body, code in (({"text": "Hi.", "voice_audio_b64": "AAAA"}, "cpu_not_yet"), ({"text": "Hi.", "voice_path": "x.wav"}, "voice_path_not_preset_cpu"), ({"text": "Hi.", "sample_rate": 48000}, "upsampler_unavailable")):
            with client.websocket_connect("/ws/stream") as ws:
                ws.send_json(body)
                message = ws.receive_json()
                assert message["code"] == code, message


@pytest.mark.asyncio
async def test_predict_returns_wav_at_24_khz_with_the_edges_trimmed(turbo_engine, monkeypatch):
    fake = FakeTurbo(pieces=5, tail=0)
    encoded = []
    monkeypatch.setattr(app_main, "_encode_audio", lambda audio, fmt, bitrate, sample_rate: encoded.append((audio, fmt, sample_rate)) or (b"RIFF", "audio/wav"))
    response = await _post(monkeypatch, turbo_engine(fake), "/predict", {"text": "Hi.", "seed": 7, "start_mode": "fast", "trim_silence_padding_ms": None})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["sample_rate"] == SR and base64.b64decode(body["audio_b64"]) == b"RIFF" and body["mime_type"] == "audio/wav"
    assert np.array_equal(encoded[0][0], np.concatenate(fake.audio(7))) and encoded[0][1:] == ("wav", SR)
    assert fake.calls[0]["mode"] == "fast"


@pytest.mark.asyncio
async def test_predict_names_the_model_or_not_but_not_the_base_model(turbo_engine, monkeypatch):
    engine = turbo_engine(FakeTurbo())
    monkeypatch.setattr(app_main, "_encode_audio", lambda *a, **k: (b"", "audio/wav"))
    assert (await _post(monkeypatch, engine, "/predict", {"text": "Hi.", "model": "TontaubeV1.1-turbo"})).status_code == 200
    response = await _post(monkeypatch, engine, "/predict", {"text": "Hi.", "model": "TontaubeV1.1"})
    assert response.status_code == 422 and response.json()["code"] == "model_not_loaded"
    response = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", "model": "TontaubeV1.1"})
    assert response.status_code == 422 and response.json()["code"] == "model_not_loaded"


@pytest.mark.asyncio
async def test_empty_speech_is_a_422(turbo_engine, monkeypatch):
    response = await _post(monkeypatch, turbo_engine(FakeTurbo(pieces=0, tail=0)), "/predict", {"text": "..."})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_text_without_readable_characters_is_a_422(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    response = await _post(monkeypatch, turbo_engine(fake), "/stream", {"text": "@@ ## @@"})
    assert response.status_code == 422 and not fake.calls


@pytest.mark.asyncio
async def test_the_end_punctuation_is_added_like_on_the_gpu(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    assert (await _post(monkeypatch, turbo_engine(fake), "/stream", {"text": "No full stop here"})).status_code == 200
    assert fake.calls[0]["text"] == "No full stop here."


@pytest.mark.asyncio
async def test_openai_speech_streams_pcm_and_accepts_any_model_name(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    response = await _post(monkeypatch, engine, "/v1/audio/speech", {"model": "tts-1", "input": "Hi.", "voice": "alloy", "response_format": "pcm"})
    assert response.status_code == 200, response.text
    assert len(response.content) // 2 == sum(len(p) for p in fake.audio(fake.calls[0]["seed"]))     # 24 kHz, 16 bit
    models = (await _request(monkeypatch, engine, "get", "/v1/models")).json()
    assert models["data"][0]["id"] == "TontaubeV1.1-turbo"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/predict", "/stream"))
async def test_voice_path_of_a_preset_reaches_the_engine_as_its_name(turbo_engine, monkeypatch, path):
    fake = FakeTurbo()
    response = await _post(monkeypatch, turbo_engine(fake), path, {"text": "Hi.", "voice_path": "samples/Juri.mp3"})
    assert response.status_code == 200, response.text
    assert fake.calls[0]["voice"] == "Juri"
    fake.calls.clear()
    assert (await _post(monkeypatch, turbo_engine(fake), path, {"text": "Hi."})).status_code == 200
    assert fake.calls[0]["voice"] is None                                   # no voice: the engine's default, as before


@pytest.mark.asyncio
@pytest.mark.parametrize("voice_path", [
    "samples/Adam.mp3",             # a sample file of the server without a preset on this engine
    "Marcus.mp3",                   # not a file of the samples folder
    "samples/nobody.mp3",           # no such file
])
async def test_voice_path_that_is_not_a_preset_is_a_422(turbo_engine, monkeypatch, voice_path):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    for path in ("/predict", "/stream"):
        response = await _post(monkeypatch, engine, path, {"text": "Hi.", "voice_path": voice_path})
        assert response.status_code == 422 and response.json()["code"] == "voice_path_not_preset_cpu", (path, response.text)
    assert not fake.calls


@pytest.mark.asyncio
async def test_openai_voice_name_is_a_preset_and_unknown_names_keep_the_default(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    for voice in ("nora", "alloy", None):
        body = {"model": "tts-1", "input": "Hi.", "response_format": "pcm", **({"voice": voice} if voice else {})}
        assert (await _post(monkeypatch, engine, "/v1/audio/speech", body)).status_code == 200
    assert [c["voice"] for c in fake.calls] == ["Nora", None, None]
    response = await _post(monkeypatch, engine, "/v1/audio/speech", {"model": "tts-1", "input": "Hi.", "voice": "Adam"})
    assert response.status_code == 400                                      # a sample voice without a preset here


@pytest.mark.asyncio
@pytest.mark.parametrize("field, code", [
    ({"voice_audio_b64": "AAAA"}, "cpu_not_yet"),
    ({"segment_controls": [{"pause": 3}], "text": ["Hi."]}, "cpu_not_yet"),
    ({"temperature": 0.5}, "cpu_unsupported_field"),
    ({"top_p": 0.9}, "cpu_unsupported_field"),
    ({"prefix_text": "Hi."}, "cpu_unsupported_field"),
    ({"max_new_tokens": 100}, "cpu_unsupported_field"),
    ({"include_timestamps": True}, "timestamps_unsupported_cpu"),
])
async def test_refused_fields_are_a_422_with_a_code_on_predict_and_stream(turbo_engine, monkeypatch, field, code):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    paths = ("/predict", "/stream") if code != "timestamps_unsupported_cpu" else ("/predict",)
    for path in paths:
        response = await _post(monkeypatch, engine, path, {"text": "Hi.", **field})
        assert response.status_code == 422 and response.json()["code"] == code, (path, response.text)
    assert not fake.calls


@pytest.mark.asyncio
async def test_include_timestamps_on_a_stream_keeps_the_routes_refusal(turbo_engine, monkeypatch):
    response = await _post(monkeypatch, turbo_engine(FakeTurbo()), "/stream", {"text": "Hi.", "include_timestamps": True})
    assert response.status_code == 422 and response.json()["code"] == "timestamps_not_streamable"


@pytest.mark.asyncio
async def test_explicit_no_effect_values_are_accepted(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    body = {"text": "Hi.", "include_timestamps": False, "mossformer2_postprocess": False, "vibevoice_postprocess": True,
            "streaming_initial_seconds": 2.8, "use_system_tag": True, "trim_silence_padding_ms": 100, "priority": "high"}
    assert (await _post(monkeypatch, turbo_engine(fake), "/stream", body)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, False])
async def test_quality_guard_is_accepted_and_has_no_effect_on_the_cpu(turbo_engine, monkeypatch, value):
    """There is no CTC guard on the CPU, so the field is a no-op (either value) and never reaches the engine."""
    fake = FakeTurbo()
    assert (await _post(monkeypatch, turbo_engine(fake), "/stream", {"text": "Hi.", "quality_guard": value})).status_code == 200
    assert "quality_guard" not in fake.calls[0]


@pytest.mark.asyncio
async def test_language_and_tag_reach_the_engine(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    assert (await _post(monkeypatch, turbo_engine(fake), "/stream", {"text": "Hallo.", "language": "de", "tag": "conversational"})).status_code == 200
    assert (fake.calls[0]["language"], fake.calls[0]["tag"]) == ("german", "conversational")


@pytest.mark.asyncio
async def test_verbalizer_rules_run_in_python_and_contextual_is_refused(turbo_engine, monkeypatch):
    from tontaube import verbalize_rules

    fake = FakeTurbo()
    engine = turbo_engine(fake)
    monkeypatch.setattr(verbalize_rules, "front_end", lambda: None)
    monkeypatch.setattr(verbalize_rules, "verbalize", lambda text: text.replace("5", "five"))
    assert (await _post(monkeypatch, engine, "/stream", {"text": "I have 5 apples.", "verbalizer": "rules"})).status_code == 200
    assert (await _post(monkeypatch, engine, "/stream", {"text": "I have 5 apples."})).status_code == 200            # the default is off
    assert [c["text"] for c in fake.calls] == ["I have five apples.", "I have 5 apples."]
    response = await _post(monkeypatch, engine, "/stream", {"text": "I have 5 apples.", "verbalizer": "contextual"})
    assert response.status_code == 422 and response.json()["code"] == "verbalizer_unavailable" and "CPU" in response.json()["error"]


# ------------------------------------------------------------------------------------------------- sample_rate
@pytest.mark.asyncio
async def test_sample_rate_24000_is_accepted_and_48000_says_the_upsampler_is_missing(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    ok = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", "sample_rate": 24000})
    assert ok.status_code == 200 and _events(ok)[0]["sample_rate"] == 24000
    for path in ("/stream",):
        refused = await _post(monkeypatch, engine, path, {"text": "Hi.", "sample_rate": 48000})
        assert refused.status_code == 422 and refused.json()["code"] == "upsampler_unavailable"
        assert "STREAM_MODEL_UPSAMPLER=1" in refused.json()["error"]
    assert len(fake.calls) == 1                                                  # the refused request never reached the engine
    bad = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", "sample_rate": 44100})
    assert bad.status_code == 422                                                # not one of the two rates


@pytest.mark.asyncio
async def test_sample_rate_is_for_the_streaming_routes(turbo_engine, monkeypatch):
    response = await _post(monkeypatch, turbo_engine(FakeTurbo()), "/predict", {"text": "Hi.", "sample_rate": 24000})
    assert response.status_code == 422 and response.json()["code"] == "sample_rate_stream_only"


@pytest.mark.asyncio
async def test_the_server_default_sample_rate_is_wired(turbo_engine, monkeypatch):
    engine = turbo_engine(FakeTurbo())
    application = _app(monkeypatch, engine)
    monkeypatch.setattr(app_main, "STREAM_MODEL_SAMPLE_RATE", 48000)             # STREAM_MODEL_SAMPLE_RATE=48000
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://testserver") as client:
        async with application.router.lifespan_context(application):
            refused = await client.post("/stream", json={"text": "Hi."})
            assert refused.status_code == 422 and refused.json()["code"] == "upsampler_unavailable"
            ok = await client.post("/stream", json={"text": "Hi.", "sample_rate": 24000})   # a request's own rate wins
            assert ok.status_code == 200


@pytest.mark.asyncio
async def test_with_the_upsampler_48000_reaches_the_engine_and_the_pieces_are_48_khz_frames(turbo_engine, monkeypatch):
    fake = FakeTurbo(upsampler=True)
    engine = turbo_engine(fake)
    assert engine.upsampler
    response = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", "seed": 4, "sample_rate": 48000})
    assert response.status_code == 200
    events = _events(response)
    assert fake.calls[0]["sample_rate"] == 48000 and all(e["sample_rate"] == 48000 for e in events[:-1])
    assert len(_pcm(events)) == 2 * len(np.concatenate(fake.audio(4)))                       # nothing lost: twice the samples
    pieces = await _collect(engine, seed=4, sample_rate=48000)
    assert all(len(p) % 960 == 0 for p in pieces[:-1])                                       # whole 20 ms frames at 48 kHz
    await _collect(engine, seed=4)
    assert "sample_rate" not in fake.calls[-1]                                               # a 24 kHz request passes nothing down
    refused = await _post(monkeypatch, turbo_engine(FakeTurbo()), "/predict", {"text": "Hi.", "sample_rate": 48000})
    assert refused.json()["code"] == "sample_rate_stream_only"


@pytest.mark.asyncio
async def test_the_servers_default_rate_48000_is_a_48_khz_stream_when_the_upsampler_is_there(turbo_engine, monkeypatch):
    fake = FakeTurbo(upsampler=True)
    engine = turbo_engine(fake)
    application = _app(monkeypatch, engine)
    monkeypatch.setattr(app_main, "STREAM_MODEL_SAMPLE_RATE", 48000)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://testserver") as client:
        async with application.router.lifespan_context(application):
            assert (await client.post("/stream", json={"text": "Hi."})).status_code == 200
            assert fake.calls[-1]["sample_rate"] == 48000
            await client.post("/stream", json={"text": "Hi.", "sample_rate": 24000})
            assert "sample_rate" not in fake.calls[-1]


# -------------------------------------------------------------------------------------- busy, controls, voices, keys
@pytest.mark.asyncio
async def test_a_full_queue_is_a_503(turbo_engine, monkeypatch):
    gate = threading.Event()
    fake = FakeTurbo(gate=gate)
    engine = turbo_engine(fake, max_queue=0)
    running = engine.generate_streaming("One.", seed=1)
    assert await asyncio.to_thread(fake.started.wait, 5)
    try:
        response = await _post(monkeypatch, engine, "/stream", {"text": "Two."})
        assert response.status_code == 503 and response.json()["code"] == "engine_busy"
        response = await _post(monkeypatch, engine, "/predict", {"text": "Two."})
        assert response.status_code == 503
        response = await _post(monkeypatch, engine, "/v1/audio/speech", {"model": "x", "input": "Two."})
        assert response.status_code == 503
    finally:
        gate.set()
        [p async for p in running]


@pytest.mark.asyncio
async def test_encode_voice_is_not_available_yet(turbo_engine, monkeypatch):
    response = await _post(monkeypatch, turbo_engine(FakeTurbo()), "/encode_voice", {"voice_audio_b64": "AAAA"})
    assert response.status_code == 422 and response.json()["code"] == "cpu_not_yet"


@pytest.mark.asyncio
async def test_controls_lists_the_model_the_fields_and_the_device(turbo_engine, monkeypatch):
    fake = FakeTurbo(threads=(6, 2, 4))
    engine = turbo_engine(fake)
    catalog = (await _request(monkeypatch, engine, "get", "/controls")).json()
    assert [c["name"] for c in catalog["controls"]] == ["rate", "pause", "pitch_range", "pitch_level", "legato"] and catalog["model"] == "TontaubeV1.1-turbo" and catalog["device"] == "CPU (12 threads)"
    assert {"text", "seed", "start_mode", "first_segment", "sample_rate"} <= set(catalog["fields"]) and "voice_path" in catalog["fields"] and "voice_audio_b64" not in catalog["fields"]


@pytest.mark.asyncio
async def test_api_key_and_readiness(monkeypatch, turbo_engine):
    monkeypatch.setattr("tontaube.config.REQUIRE_API_KEY", True)
    monkeypatch.setattr("tontaube.config.TTS_API_KEY", "secret")
    engine = turbo_engine(FakeTurbo())
    assert (await _post(monkeypatch, engine, "/predict", {"text": "Hi."})).status_code == 401
    assert (await _post(monkeypatch, engine, "/stream", {"text": "Hi."})).status_code == 401
    application = _app(monkeypatch, engine)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url="http://testserver") as client:
        assert (await client.get("/readyz")).status_code == 503
        async with application.router.lifespan_context(application):
            assert (await client.get("/readyz")).status_code == 200
            ok = await client.post("/stream", json={"text": "Hi."}, headers={"x-api-key": "secret"})
            assert ok.status_code == 200


# ---------------------------------------------------------------------------- settings of `--model turbo`
def _config_env(**env):
    base = {k: v for k, v in os.environ.items() if k not in ("TTS_MODEL", "LITE_DEVICE", "STREAM_MODEL_PATH", "STREAM_MODEL_ONLY",
                                                              "STREAM_MODEL_SAMPLE_RATE", "STREAM_MODEL_FIRST_SEGMENT", "TTS_BACKEND",
                                                              "STREAM_MODEL_TIER")}
    return {**base, **env}


def _config(code, **env):
    return subprocess.run([sys.executable, "-c", f"import os, tontaube.config as c\n{code}"], capture_output=True, text=True, env=_config_env(**env), timeout=120)


def test_model_turbo_on_the_cpu_is_its_own_mode():
    r = _config("print(c.TTS_MODEL, c.LITE_ON_CPU, c.TURBO_ON_CPU, c.SERVING_PROFILE, os.environ.get('STREAM_MODEL_FIRST_SEGMENT'), "
                "os.environ.get('STREAM_MODEL_ONLY'))", TTS_MODEL="turbo", LITE_DEVICE="cpu")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["turbo", "True", "True", "None", "short", "None"]


def test_model_turbo_on_the_gpu_is_the_streaming_model_alone_with_a_local_package(tmp_path):
    r = _config("print(c.TTS_MODEL, c.TURBO_ON_CPU, os.environ['STREAM_MODEL_ONLY'], os.environ['STREAM_MODEL_PATH'])",
                TTS_MODEL="turbo", LITE_DEVICE="cuda", STREAM_MODEL_PATH=str(tmp_path), STREAM_MODEL_TIER="off")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["turbo", "False", "1", str(tmp_path)]


def test_model_turbo_on_the_gpu_downloads_its_package_without_the_cpu_folder(monkeypatch, tmp_path):
    import huggingface_hub

    from tontaube import turbo_sources

    seen = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: seen.update(repo=repo, **kw) or str(tmp_path))
    assert turbo_sources.gpu_package_path() == str(tmp_path)
    assert seen["repo"] == "TontaubeAI/TontaubeV1.1-Turbo" and seen["revision"] == turbo_sources.REVISION
    assert "cpu/**" in seen["ignore_patterns"]
    from huggingface_hub.utils import filter_repo_objects

    assert list(filter_repo_objects(["config.json", "cpu/cb0.bin"], ignore_patterns=seen["ignore_patterns"])) == ["config.json"]
    from turbo.cpu import weights

    assert (weights.REPO, weights.REVISION) == (turbo_sources.REPO, turbo_sources.REVISION)     # one pin for both devices


def test_the_base_model_with_a_streaming_package_on_the_cpu_is_refused_naming_the_right_command(tmp_path):
    r = _config("pass", TTS_MODEL="v1.1", LITE_DEVICE="cpu", STREAM_MODEL_PATH=str(tmp_path))
    assert r.returncode != 0
    assert "tontaube serve --model turbo --device cpu" in r.stderr


def test_turbo_needs_the_lite_backend_and_the_rates_are_checked():
    r = _config("pass", TTS_MODEL="turbo", LITE_DEVICE="cpu", TTS_BACKEND="vllm")
    assert r.returncode != 0 and "lite backend" in r.stderr
    r = _config("pass", TTS_MODEL="turbo", LITE_DEVICE="cpu", STREAM_MODEL_SAMPLE_RATE="44100")
    assert r.returncode != 0 and "STREAM_MODEL_SAMPLE_RATE" in r.stderr
    r = _config("print(c.STREAM_MODEL_SAMPLE_RATE)", TTS_MODEL="turbo", LITE_DEVICE="cpu", STREAM_MODEL_SAMPLE_RATE="48000")
    assert r.returncode == 0 and r.stdout.strip() == "48000"
    r = _config("print(c.STREAM_MODEL_SAMPLE_RATE)")
    assert r.stdout.strip() == "24000"


def test_cli_serve_model_turbo_sets_the_model_and_the_device(monkeypatch):
    from tontaube import cli

    served = []
    monkeypatch.setitem(sys.modules, "tontaube.main", SimpleNamespace(main=lambda host, port: served.append((host, port))))
    monkeypatch.setattr("tontaube.torch_variant.check_torch_variant", lambda argv: None)
    for name in ("TTS_MODEL", "LITE_DEVICE"):  # setenv first, so that monkeypatch restores (removes) the value cli.main sets
        monkeypatch.setenv(name, "x")
        monkeypatch.delenv(name)
    cli.main(["serve", "--model", "turbo", "--device", "cpu"])
    assert os.environ["TTS_MODEL"] == "turbo" and os.environ["LITE_DEVICE"] == "cpu" and served == [(None, None)]
    cli.main(["serve", "--model", "turbo", "--device", "gpu"])
    assert os.environ["LITE_DEVICE"] == "cuda"
    with pytest.raises(SystemExit):
        cli.main(["serve", "--model", "turbo2"])


def test_preflight_of_the_cpu_server_checks_cpu_settings_library_and_weights(monkeypatch, tmp_path):
    from tontaube import turbo_cpu as tc
    import turbo.cpu.engine as eng
    import turbo.cpu.weights as w

    monkeypatch.setattr(eng, "cpu_missing", lambda *a, **k: "")
    monkeypatch.setattr(eng, "engine_library", lambda: tmp_path / "libturbo_cpu-linux-x86_64-abc.so")

    class W:
        def cb0_and_adapter(self):
            return tmp_path / "cpu" / "cb0.bin", tmp_path / "cpu" / "adapter"

        decoder = default_voice = staticmethod(lambda: None)
        upsampler = staticmethod(lambda: asked.append("bwe"))

    asked = []
    monkeypatch.setattr(w, "Weights", W)
    monkeypatch.delenv("STREAM_MODEL_UPSAMPLER", raising=False)
    monkeypatch.setenv("STREAM_MODEL_CPU_THREADS", "4,2,2")
    line = tc.preflight()
    assert "4/2/2" in line and "libturbo_cpu-linux-x86_64-abc.so" in line and str(tmp_path / "cpu") in line and not asked   # upsampler off by default
    monkeypatch.setattr(eng, "cpu_missing", lambda *a, **k: "this CPU lacks AVX2")
    with pytest.raises(RuntimeError, match="lacks AVX2"):
        tc.preflight()
    monkeypatch.setattr(eng, "cpu_missing", lambda *a, **k: "")
    monkeypatch.setenv("STREAM_MODEL_UPSAMPLER", "1")
    tc.preflight()
    assert asked == ["bwe"]                                                          # STREAM_MODEL_UPSAMPLER=1: its weights are fetched
    monkeypatch.delenv("STREAM_MODEL_UPSAMPLER")
    monkeypatch.setattr("tontaube.config.STREAM_MODEL_SAMPLE_RATE", 48000)
    tc.preflight()
    assert asked == ["bwe", "bwe"]                                                   # a 48 kHz default implies it
    monkeypatch.setenv("STREAM_MODEL_UPSAMPLER", "0")
    with pytest.raises(ValueError, match="needs the upsampler"):
        tc.preflight()
    monkeypatch.delenv("STREAM_MODEL_UPSAMPLER")
    monkeypatch.setattr("tontaube.config.STREAM_MODEL_SAMPLE_RATE", 24000)
    monkeypatch.setenv("STREAM_MODEL_CPU_THREADS", "4,2")
    with pytest.raises(ValueError, match="STREAM_MODEL_CPU_THREADS"):
        tc.preflight()


# ------------------------------------------------------------------------------------------ style sliders and voices
# control-token ids of turbo/cpu/controls.json: rate 180345..49, pause 180350..54, pitch_range 55..60, pitch_level 61..65, ...
RATE, PAUSE = 180345, 180350


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/stream", "/predict"])
async def test_style_sliders_reach_the_engine_as_header_ids(turbo_engine, monkeypatch, path):
    """controls -> the server's ControlCatalog -> ids in spec order, put into the header in front of <|im_end|>."""
    fake = FakeTurbo()
    response = await _post(monkeypatch, turbo_engine(fake), path, {"text": "Hi.", "seed": 1, "controls": {"pause": 4, "rate": 1}, "tag": "audiobook"})
    assert response.status_code == 200, response.text
    call = fake.calls[0]
    assert call["header_ids"] == [1, 2, RATE + 1, PAUSE + 4, 151645, 198] and call["tag"] == "audiobook"
    await _post(monkeypatch, turbo_engine(fake), path, {"text": "Hi.", "controls": "<|ctrl_pitch_level_02|>"})        # a token string, as on the GPU
    assert fake.calls[1]["header_ids"][2:-2] == [RATE + 5 + 5 + 6 + 2]
    await _post(monkeypatch, turbo_engine(fake), path, {"text": "Hi."})
    assert "header_ids" not in fake.calls[2]                                         # no sliders: the table's header, nothing passed down


@pytest.mark.asyncio
async def test_sliders_with_the_fast_start_mode_keep_its_own_pause(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    engine = turbo_engine(fake)
    ok = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", "start_mode": "fast", "controls": {"rate": 2}})
    assert ok.status_code == 200 and fake.calls[0]["header_ids"][2:-2] == [RATE + 2, PAUSE + 3]       # spec order, pause 3 from the fast start
    clash = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", "start_mode": "fast", "controls": {"pause": 4}})
    assert clash.status_code == 422 and clash.json()["code"] == "start_mode_conflict" and len(fake.calls) == 1
    for body in ({"controls": {"nonsense": 1}}, {"controls": {"pause": 9}}, {"controls": {"hesitation": 1}}):
        bad = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", **body})
        assert bad.status_code == 422, body                                           # unknown, out of range, not offered: refused
    assert len(fake.calls) == 1


@pytest.mark.asyncio
async def test_segment_controls_are_not_on_the_cpu_yet(turbo_engine, monkeypatch):
    response = await _post(monkeypatch, turbo_engine(FakeTurbo()), "/stream", {"text": ["Hi."], "segment_controls": [{"pause": 3}]})
    assert response.status_code == 422 and response.json()["code"] == "cpu_not_yet"


@pytest.mark.asyncio
async def test_voice_tokens_with_their_latents_reach_the_engine_as_a_voice(turbo_engine, monkeypatch):
    from tontaube.voice_latents import pack_voice_latents

    fake = FakeTurbo()
    engine = turbo_engine(fake)
    tokens = [list(range(30)), list(range(100, 130)), [0] * 30]
    latents = np.random.default_rng(0).normal(size=(18, 64)).astype(np.float32)
    body = {"text": "Hi.", "voice_tokens": tokens, "voice_latents": pack_voice_latents(latents).model_dump()}
    assert (await _post(monkeypatch, engine, "/stream", body)).status_code == 200
    voice = fake.calls[0]["voice"]
    assert voice.tokens.shape == (30, 2) and voice.tokens[:, 0].tolist() == tokens[0] and voice.tokens[:, 1].tolist() == tokens[1]
    assert voice.latents.shape == (18, 64) and np.allclose(voice.latents, latents, atol=2e-3)
    alone = await _post(monkeypatch, engine, "/stream", {"text": "Hi.", "voice_tokens": tokens})
    assert alone.status_code == 422 and alone.json()["code"] == "model_voice_tokens_unsupported"     # the streaming routes' own refusal
    alone = await _post(monkeypatch, engine, "/predict", {"text": "Hi.", "voice_tokens": tokens})
    assert alone.status_code == 422 and alone.json()["code"] == "cpu_not_yet"
