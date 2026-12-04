"""Where TontaubeV1.1 Flash (TTS_MODEL=flash, the OpenAI route) meets the streaming model (model
"TontaubeV1.1-turbo", format "pcm16"): the combinations the two feature sets each tested only on their own."""
import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tontaube.config import MODEL_VERSION, STREAM_MODEL_NAME
from tontaube.stream_writers import PcmStreamWriter, pcm16
from tests.test_flash_server import FakeFlash, FakeFlash48, flash_engine  # noqa: F401
from tests.test_openai_api import FakeV11, _call, _speech


def _events(response):
    return [json.loads(line[6:]) for line in response.text.split("\n\n") if line.startswith("data: ")]


def _pcm(response) -> bytes:
    events = _events(response)
    assert events[-1] == {"done": True}
    return b"".join(base64.b64decode(e["audio_b64"]) for e in events[:-1])


# ---------------------------------------------------------------- format "pcm16" on a Flash server
@pytest.mark.asyncio
async def test_flash_pcm16_at_24_khz_is_the_engine_audio(monkeypatch, flash_engine):
    fake = FakeFlash(frames=6)
    response = await _call(monkeypatch, flash_engine(fake), "/stream", {"text": "Hi.", "seed": 3, "format": "pcm16"})
    assert response.status_code == 200
    assert _pcm(response) == pcm16(fake.speak("Hi.", seed=3)).astype("<i2").tobytes()


@pytest.mark.asyncio
async def test_flash_pcm16_from_a_48_khz_engine_keeps_its_rate(monkeypatch, flash_engine):
    fake = FakeFlash48(frames=6)
    response = await _call(monkeypatch, flash_engine(fake), "/stream", {"text": "Hi.", "seed": 3, "format": "pcm16"})
    assert response.status_code == 200
    assert {e["sample_rate"] for e in _events(response)[:-1]} == {48000}   # the engine's own rate, named in every event
    assert len(_pcm(response)) // 2 == len(fake.speak("Hi.", seed=3))     # the whole utterance, not resampled


@pytest.mark.asyncio
async def test_flash_pcm16_is_for_stream_only(monkeypatch, flash_engine):
    engine = flash_engine(FakeFlash())
    assert (await _call(monkeypatch, engine, "/predict", {"text": "Hi.", "format": "pcm16"})).status_code == 422


@pytest.mark.asyncio
async def test_flash_refuses_the_streaming_model_fields(monkeypatch, flash_engine):
    engine = flash_engine(FakeFlash())
    for fields in ({"model": STREAM_MODEL_NAME}, {"start_mode": "fast"}, {"first_segment": "short"}):
        response = await _call(monkeypatch, engine, "/stream", {"text": "Hi.", **fields})
        assert response.status_code == 422, fields


def test_pcm_stream_writer_takes_numpy_audio():
    audio = np.array([0.0, 0.5, -0.5, 2.0], np.float32)
    assert PcmStreamWriter(24000).write_chunk(audio) == np.array([0, 16383, -16383, 32767], "<i2").tobytes()


# ---------------------------------------------------------------- the OpenAI route and the streaming model
class _StreamOnly(FakeV11):
    stream_model = object()
    controls = SimpleNamespace(public_by_name={"pause": SimpleNamespace(n_bins=5)})              # start mode fast sets the slider `pause`
    config = SimpleNamespace(stream_model_start_mode="fast")

    def serves_default_model(self):
        return False


@pytest.mark.asyncio
async def test_openai_route_names_the_streaming_model(monkeypatch):
    fake = _StreamOnly()
    body = _speech(model=STREAM_MODEL_NAME, response_format="pcm")
    response = await _call(monkeypatch, fake, "/v1/audio/speech", body, model="v1.1")
    assert response.status_code == 200 and len(response.content) == 2 * 3000
    assert fake.calls[0]["model"] == STREAM_MODEL_NAME


@pytest.mark.asyncio
async def test_openai_route_on_a_stream_model_only_server_maps_other_names_to_it(monkeypatch):
    fake = _StreamOnly()
    response = await _call(monkeypatch, fake, "/v1/audio/speech", _speech(response_format="pcm"), model="v1.1")
    assert response.status_code == 200 and fake.calls[0]["model"] == STREAM_MODEL_NAME     # "tts-1": the served model
    response = await _call(monkeypatch, fake, "/v1/audio/speech", _speech(model=MODEL_VERSION, response_format="pcm"),
                           model="v1.1")
    assert response.status_code == 400 and STREAM_MODEL_NAME in response.json()["error"]["message"]
    assert len(fake.calls) == 1


@pytest.mark.asyncio
async def test_openai_route_default_model_is_unchanged(monkeypatch):
    fake = FakeV11()
    response = await _call(monkeypatch, fake, "/v1/audio/speech", _speech(response_format="pcm"), model="v1.1")
    assert response.status_code == 200 and "model" not in fake.calls[0]
    assert MODEL_VERSION  # the default model needs no `model` argument


# ---------------------------------------------------------------- the deprecated name "TontaubeV1.1-stream"
def test_deprecated_model_name_maps_to_turbo(caplog):
    import logging

    logging.getLogger("tontaube").addHandler(caplog.handler)   # the runtime logger does not propagate
    from tontaube.config import MODEL_ALIASES, canonical_model_name
    from tontaube.main import TTSRequest

    assert MODEL_ALIASES == {"TontaubeV1.1-stream": "TontaubeV1.1-turbo"} and STREAM_MODEL_NAME == "TontaubeV1.1-turbo"
    try:
        assert TTSRequest(text="Hi.", model="TontaubeV1.1-stream").model == STREAM_MODEL_NAME
        assert sum("deprecated name" in r.getMessage() for r in caplog.records) == 1
        caplog.clear()
        assert TTSRequest(text="Hi.", model=STREAM_MODEL_NAME).model == STREAM_MODEL_NAME
        assert TTSRequest(text="Hi.").model == MODEL_VERSION
        assert not any("deprecated" in r.getMessage() for r in caplog.records)
    finally:
        logging.getLogger("tontaube").removeHandler(caplog.handler)
    assert canonical_model_name(MODEL_VERSION) == MODEL_VERSION and canonical_model_name(None) is None
    with pytest.raises(ValueError, match="unknown model"):
        TTSRequest(text="Hi.", model="TontaubeV1.1-fast")


@pytest.mark.asyncio
async def test_openai_route_accepts_the_deprecated_name(monkeypatch):
    fake = _StreamOnly()
    body = _speech(model="TontaubeV1.1-stream", response_format="pcm")
    response = await _call(monkeypatch, fake, "/v1/audio/speech", body, model="v1.1")
    assert response.status_code == 200 and fake.calls[0]["model"] == STREAM_MODEL_NAME
