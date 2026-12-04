"""Turbo as the default model of POST /stream and /ws/stream where the server loads it, and the `verbalizer` field
(rules / contextual / off) with Turbo and the base model, with fake engines. The stream formats and the verbalizer
modes by themselves are in test_stream_api.py."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tontaube.config import MODEL_VERSION, STREAM_MODEL_NAME
from tontaube.main import TTSRequest, _default_stream_model
from tests.test_flash_server import needs_opus
from tests.test_openai_api import _call


def _events(response):
    return [json.loads(line[6:]) for line in response.text.split("\n\n") if line.startswith("data: ")]


class FakeVerbalizer:
    def __init__(self):
        self.calls = []

    async def verbalize(self, text):
        self.calls.append(text)
        return text.replace("5", "five")

    async def verbalize_continuation(self, context, text):
        self.calls.append((context, text))
        return text.replace("5", "five")


class FakeV11:
    """TontaubeV1.1's streaming interface (24 kHz pieces, the keyword arguments recorded) with or without Turbo."""

    can_stream = True
    sample_rate = 24000

    def __init__(self, turbo=True, only=False, verbalizer=None):
        self.stream_model = object() if turbo else None
        self.only, self.verbalizer, self.calls = only, verbalizer, []
        self.controls = SimpleNamespace(public_by_name={"pause": SimpleNamespace(n_bins=5)})      # start mode fast sets the slider `pause`
        self.config = SimpleNamespace(stream_model_start_mode="fast", verbalize_prefix_context=True)

    def serves_default_model(self):
        return not self.only

    async def generate_streaming(self, text, **kwargs):
        self.calls.append({"text": text, **kwargs})
        pre = kwargs.get("text_preprocessor")
        self.spoken = [await pre(t) for t in ([text] if isinstance(text, str) else text)] if pre else text
        for _ in range(3):
            yield np.full(480, 0.1, np.float32)


@pytest.fixture
def rules(monkeypatch):
    """The rule verbalizer replaced by a stand-in (the C++ front end is built on first use)."""
    from tontaube import verbalize_rules

    seen = []
    monkeypatch.setattr(verbalize_rules, "front_end", lambda: None)
    monkeypatch.setattr(verbalize_rules, "verbalize", lambda text: (seen.append(text), text.replace("5", "RULE5"))[1])
    return seen


# ---------------------------------------------------------------- the default model
def test_default_model_is_turbo_where_loaded_and_the_base_model_stays_selectable():
    turbo, plain, only = FakeV11(), FakeV11(turbo=False), FakeV11(only=True)
    assert _default_stream_model(TTSRequest(text="x"), turbo).model == STREAM_MODEL_NAME
    assert _default_stream_model(TTSRequest(text="x", model=MODEL_VERSION), turbo).model == MODEL_VERSION
    assert _default_stream_model(TTSRequest(text="x", model=STREAM_MODEL_NAME), turbo).model == STREAM_MODEL_NAME
    assert _default_stream_model(TTSRequest(text="x"), plain).model == MODEL_VERSION         # no Turbo: no error
    assert _default_stream_model(TTSRequest(text="x"), only).model == STREAM_MODEL_NAME
    # Turbo takes neither voice_tokens nor a prefix: such a request keeps the base model while it is served
    for fields in ({"voice_tokens": [[1], [1], [1], [1]]}, {"prefix_text": "Before."}):
        assert _default_stream_model(TTSRequest(text="x", **fields), turbo).model == MODEL_VERSION
        assert _default_stream_model(TTSRequest(text="x", **fields), only).model == STREAM_MODEL_NAME


@pytest.mark.asyncio
async def test_stream_route_uses_turbo_by_default_and_the_base_model_when_named(monkeypatch):
    engine = FakeV11()
    assert (await _call(monkeypatch, engine, "/stream", {"text": "Hi."}, model="v1.1")).status_code == 200
    assert engine.calls[-1]["model"] == STREAM_MODEL_NAME
    assert (await _call(monkeypatch, engine, "/stream", {"text": "Hi.", "model": MODEL_VERSION}, model="v1.1")).status_code == 200
    assert "model" not in engine.calls[-1]                              # the base model needs no argument
    assert (await _call(monkeypatch, engine, "/stream", {"text": "Hi.", "model": "TontaubeV1.1-stream"}, model="v1.1")).status_code == 200
    assert engine.calls[-1]["model"] == STREAM_MODEL_NAME               # the deprecated name
    plain = FakeV11(turbo=False)
    assert (await _call(monkeypatch, plain, "/stream", {"text": "Hi."}, model="v1.1")).status_code == 200
    assert "model" not in plain.calls[-1]
    # start_mode names Turbo's behavior: with no model it now reaches Turbo instead of an error
    assert (await _call(monkeypatch, engine, "/stream", {"text": "Hi.", "start_mode": "fast"}, model="v1.1")).status_code == 200


@pytest.mark.asyncio
async def test_predict_and_the_openai_route_keep_the_base_model(monkeypatch):
    engine = FakeV11()
    response = await _call(monkeypatch, engine, "/v1/audio/speech", {"model": "tts-1", "input": "Hi.", "response_format": "pcm"}, model="v1.1")
    assert response.status_code == 200 and "model" not in engine.calls[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, STREAM_MODEL_NAME, MODEL_VERSION])
async def test_stream_verbalizes_by_mode_segment_zero_first_and_the_rest_just_in_time(monkeypatch, rules, model):
    verbalizer = FakeVerbalizer()
    text = ["It is 5 now.", "Then 5 more."]
    fields = {} if model is None else {"model": model}
    for body, expect in (
        ({"verbalizer": "off"}, text),
        ({"verbalizer": "rules"}, [t.replace("5", "RULE5") for t in text]),
        ({"verbalizer": "contextual"}, [t.replace("5", "five") for t in text]),
        ({"use_verbalization": True}, [t.replace("5", "five") for t in text]),
        ({}, text),
    ):
        engine = FakeV11(verbalizer=verbalizer)
        response = await _call(monkeypatch, engine, "/stream", {"text": text, **fields, **body}, model="v1.1")
        assert response.status_code == 200, (body, response.text)
        assert (engine.calls[0]["text_preprocessor"] is None) == (expect == text), body
        assert [s.strip() for s in engine.spoken] == [s.strip() for s in expect], body


# ---------------------------------------------------------------- /ws/stream
def _ws_run(monkeypatch, engine, body):
    from fastapi.testclient import TestClient

    from tests.test_openai_api import _app

    with TestClient(_app(monkeypatch, engine, "v1.1")) as client:
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json(body)
            messages = []
            while True:
                message = ws.receive()
                if message.get("type") == "websocket.close":
                    return messages
                messages.append(json.loads(message["text"]) if message.get("text") else message["bytes"])
                if messages[-1] == {"done": True}:
                    return messages


@needs_opus
def test_ws_stream_uses_turbo_by_default_and_the_base_model_when_named(monkeypatch):
    engine = FakeV11()
    assert _ws_run(monkeypatch, engine, {"text": "Hi."})[-1] == {"done": True}
    assert engine.calls[-1]["model"] == STREAM_MODEL_NAME
    assert _ws_run(monkeypatch, engine, {"text": "Hi.", "model": MODEL_VERSION})[-1] == {"done": True}
    assert "model" not in engine.calls[-1]
    plain = FakeV11(turbo=False)
    assert _ws_run(monkeypatch, plain, {"text": "Hi."})[-1] == {"done": True} and "model" not in plain.calls[-1]
