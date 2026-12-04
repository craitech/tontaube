"""`voice_latents`: the format (tontaube/voice_latents.py), /encode_voice returning them (from audio or from tokens alone),
and Turbo taking a voice as `voice_tokens` + `voice_latents` on /stream, with fake engines."""
import base64

import numpy as np
import pytest
from pydantic import ValidationError

from tontaube.config import MODEL_VERSION, STREAM_MODEL_NAME
from tontaube.direct.stream import given_voice
from tontaube.main import TTSRequest, _default_stream_model
from tontaube.utils import VoicePromptError
from tontaube.voice_latents import VOICE_LATENTS_CODEC, VoiceLatents, pack_voice_latents
from tests.test_encode_voice import _FakeEngine, _post
from tests.test_openai_api import _call
from tests.test_turbo_defaults import FakeV11

TOKENS = [list(range(40)), [7] * 40, [8] * 40, [9] * 40]


def _latents(frames=24):
    return np.linspace(-1, 1, frames * 64, dtype=np.float32).reshape(frames, 64)


def _packed(frames=24):
    return pack_voice_latents(_latents(frames)).model_dump()


# ---------------------------------------------------------------- the format
def test_pack_round_trips_at_float16_precision():
    packed = pack_voice_latents(_latents())
    assert packed.codec == VOICE_LATENTS_CODEC and packed.dtype == "float16" and packed.shape == [24, 64]
    assert len(base64.b64decode(packed.data)) == 24 * 64 * 2
    np.testing.assert_allclose(VoiceLatents(**packed.model_dump()).array(), _latents(), atol=1e-3)


@pytest.mark.parametrize("change", [
    {"codec": "vibevoice_acoustic_v2"},                     # another encoder: refused, never read as these
    {"shape": [24, 32]},
    {"shape": [0, 64]},
    {"shape": [25, 64]},                                    # data too short for the shape
    {"data": "not base64!"},
    {"dtype": "float32"},
])
def test_invalid_latents_are_refused(change):
    with pytest.raises(ValidationError):
        VoiceLatents(**{**_packed(), **change})


def test_latents_go_with_voice_tokens():
    with pytest.raises(ValidationError):
        TTSRequest(text="x", voice_latents=_packed())
    with pytest.raises(ValidationError):
        TTSRequest(text="x", voice_audio_b64="QUJD", voice_latents=_packed())
    assert TTSRequest(text="x", voice_tokens=TOKENS, voice_latents=_packed()).voice_latents.shape == [24, 64]


# ---------------------------------------------------------------- the voice Turbo builds from them
def test_given_voice_cuts_codes_and_latents_to_whole_units():
    codes, latents = given_voice(TOKENS, _latents(24), seconds=10.0)
    assert codes.shape == (40, 2) and latents.shape == (24, 64)            # 40 frames = 8 units = 24 latents
    assert codes[:, 0].tolist() == TOKENS[0] and codes[:, 1].tolist() == TOKENS[1]
    codes, latents = given_voice(TOKENS, _latents(10), seconds=10.0)       # fewer latents: 10 -> 15 frames
    assert codes.shape == (15, 2) and latents.shape == (9, 64)
    codes, latents = given_voice(TOKENS, _latents(24), seconds=1.2)        # 15 frames at 12.5 Hz
    assert codes.shape == (15, 2) and latents.shape == (9, 64)
    with pytest.raises(VoicePromptError):
        given_voice(TOKENS[:1], _latents(), seconds=10.0)
    with pytest.raises(VoicePromptError):
        given_voice(TOKENS, _latents(2), seconds=10.0)                     # under 0.4 s


# ---------------------------------------------------------------- the default model of /stream
def test_tokens_with_latents_get_turbo_and_tokens_alone_keep_the_base_model():
    turbo = FakeV11()
    with_latents = TTSRequest(text="x", voice_tokens=TOKENS, voice_latents=_packed())
    assert _default_stream_model(with_latents, turbo).model == STREAM_MODEL_NAME
    assert _default_stream_model(TTSRequest(text="x", voice_tokens=TOKENS), turbo).model == MODEL_VERSION
    named = TTSRequest(text="x", voice_tokens=TOKENS, voice_latents=_packed(), model=MODEL_VERSION)
    assert _default_stream_model(named, turbo).model == MODEL_VERSION                  # the base model stays selectable
    prefixed = TTSRequest(text="x", voice_tokens=TOKENS, voice_latents=_packed(), prefix_text="Before.")
    assert _default_stream_model(prefixed, turbo).model == MODEL_VERSION               # Turbo takes no prefix


@pytest.mark.asyncio
async def test_stream_hands_the_latents_to_turbo(monkeypatch):
    engine = FakeV11()
    body = {"text": "Hi.", "voice_tokens": TOKENS, "voice_latents": _packed()}
    response = await _call(monkeypatch, engine, "/stream", body, model="v1.1")
    assert response.status_code == 200
    call = engine.calls[-1]
    assert call["model"] == STREAM_MODEL_NAME and call["voice_tokens"] == TOKENS
    assert call["voice_latents"].shape == [24, 64]
    response = await _call(monkeypatch, engine, "/stream", {"text": "Hi.", "voice_tokens": TOKENS}, model="v1.1")
    assert response.status_code == 200 and engine.calls[-1].get("model", MODEL_VERSION) == MODEL_VERSION
    assert "voice_latents" not in engine.calls[-1]
    named = {"text": "Hi.", "voice_tokens": TOKENS, "model": STREAM_MODEL_NAME}       # Turbo named, no latents
    response = await _call(monkeypatch, engine, "/stream", named, model="v1.1")
    assert response.status_code == 422 and response.json()["code"] == "model_voice_tokens_unsupported"


# ---------------------------------------------------------------- /encode_voice
class _LatentsEngine(_FakeEngine):
    def __init__(self):
        super().__init__()
        self.latent_calls = []

    def encode_voice_latents(self, voice_audio_b64=None, voice_tokens=None):
        self.latent_calls.append((voice_audio_b64, voice_tokens))
        return _latents(24)


@pytest.mark.asyncio
async def test_encode_voice_returns_latents_from_audio(monkeypatch):
    engine = _LatentsEngine()
    response = await _post(monkeypatch, {"voice_audio_b64": "QUJD"}, engine)
    assert response.status_code == 200
    body = response.json()
    assert engine.latent_calls == [("QUJD", None)]
    latents = VoiceLatents(**body["voice_latents"])
    np.testing.assert_allclose(latents.array(), _latents(24), atol=1e-3)
    # the response is accepted unchanged as the voice of a /stream request
    assert TTSRequest(text="x", voice_tokens=body["voice_tokens"], voice_latents=body["voice_latents"])


@pytest.mark.asyncio
async def test_encode_voice_from_tokens_returns_them_with_latents(monkeypatch):
    engine = _LatentsEngine()
    rows = [list(range(40))] + [[100 + i] * 40 for i in range(7)]                   # all 8 DualCodec rows
    response = await _post(monkeypatch, {"voice_tokens": rows}, engine)
    assert response.status_code == 200
    body = response.json()
    assert engine.calls == [] and engine.latent_calls == [(None, rows)]            # nothing encoded from audio
    assert body["voice_tokens"] == rows and body["n_codebooks"] == 8 and body["n_tokens"] == 40
    assert body["voice_latents"]["shape"] == [24, 64]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {},
    {"voice_audio_b64": "QUJD", "voice_tokens": TOKENS},
    {"voice_tokens": TOKENS[:1]},
    {"voice_tokens": [list(range(40)), [1] * 39]},
])
async def test_encode_voice_needs_exactly_one_valid_source(monkeypatch, body):
    assert (await _post(monkeypatch, body, _LatentsEngine())).status_code == 422


@pytest.mark.asyncio
async def test_encode_voice_without_vibevoice_returns_no_latents(monkeypatch):
    response = await _post(monkeypatch, {"voice_audio_b64": "QUJD"}, _FakeEngine())
    assert response.status_code == 200 and response.json()["voice_latents"] is None
