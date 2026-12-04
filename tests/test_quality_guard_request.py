"""The request field `quality_guard` of the streaming routes (GPU): the CB0-CTC guard of one request.

true (the default) is the server's configured behaviour, unchanged; false skips the guard and its retries for that request only.
Without the field nothing is passed down (the call is exactly the call of the version before the field existed). On the CPU
server the field is a no-op (tests/test_turbo_server.py). /predict refuses it with `quality_guard_stream_only`.
"""

import pytest

from tests.test_cb0_guard import BASE, PLAIN, _config, _engine, _out, _recognizer, _segment
from tests.test_direct_stream import _FakeDirect, _tts, _collect
from tests.test_openai_api import _call
from tests.test_stream_api import FakeV11, _events
from tontaube.inference import TTSEngine
from tontaube.main import TTSRequest


# ------------------------------------------------------------------------------------------ the guard itself
def test_the_segment_checks_skip_the_guard_only_when_asked():
    engine = TTSEngine(_config())
    engine.cb0_ctc = object()
    assert engine._cb0_segment_checks(PLAIN, "Hello there.", False)[1] is not None
    assert engine._cb0_segment_checks(PLAIN, "Hello there.", False, True)[1] is not None
    assert engine._cb0_segment_checks(PLAIN, "Hello there.", False, quality_guard=False)[1] is None


@pytest.mark.asyncio
async def test_false_skips_the_guard_and_its_retries_and_the_default_is_unchanged():
    outputs = [_out(80, 20), _out(80, 21), _out(80, 22)]
    rec = _recognizer({20: 0.8, 21: 0.8, 22: 0.1})        # the first two attempts are bad (CER 0.8), the third is clean
    default = _engine(_config(), list(outputs), rec)
    codes = await _segment(default)
    assert default._generate_with_engine.await_count == 3 and rec.recognize.call_count == 3
    assert codes[0] == BASE + 22                           # retried until the guard accepted

    explicit = _engine(_config(), list(outputs), _recognizer({20: 0.8, 21: 0.8, 22: 0.1}))
    assert await _segment(explicit) == codes               # no field = quality_guard True = the same

    rec_off = _recognizer({20: 0.8, 21: 0.8, 22: 0.1})
    off = _engine(_config(), list(outputs), rec_off)
    with_off = await _segment_without_guard(off)
    assert off._generate_with_engine.await_count == 1 and rec_off.recognize.call_count == 0
    assert with_off[0] == BASE + 20                        # the first attempt, scored by nobody


async def _segment_without_guard(engine):
    from types import SimpleNamespace
    from unittest.mock import patch

    with patch('tontaube.inference.tokenize_text', return_value=[10]), patch(
            'tontaube.inference.SamplingParams', side_effect=lambda **kwargs: SimpleNamespace(**kwargs)):
        codes, _ = await engine._generate_semantic_segment(
            seg_idx=0, segments=['a' * 100], prev_chunk_global=None,
            sampling=dict(temperature=0.8, top_p=0.95, top_k=50, seed=1),
            voice_prompt=(None, None), prefix=None, max_new_tokens=400, system_tag=PLAIN, quality_guard=False)
    return codes


# ------------------------------------------------------------------------------------------ the streaming model
def test_the_streaming_model_hands_the_switch_to_every_segment():
    for kwargs, want in (({}, True), ({"quality_guard": True}, True), ({"quality_guard": False}, False)):
        tts, calls = _tts([list(range(10, 23)), list(range(30, 42))], _FakeDirect())
        _collect(tts, ["one.", "two."], **kwargs)
        assert [call["quality_guard"] for call in calls] == [want, want]


# ------------------------------------------------------------------------------------------ the routes
@pytest.mark.asyncio
async def test_stream_passes_false_down_and_nothing_when_the_field_is_omitted_or_true(monkeypatch):
    engine = FakeV11()
    for body in ({"text": "Hi."}, {"text": "Hi.", "quality_guard": True}, {"text": "Hi.", "quality_guard": False}):
        response = await _call(monkeypatch, engine, "/stream", body, model="v1.1")
        assert response.status_code == 200 and _events(response)[-1] == {"done": True}
    omitted, true, false = engine.calls
    assert "quality_guard" not in omitted and "quality_guard" not in true   # the very call of before the field existed
    assert false["quality_guard"] is False
    assert {k: v for k, v in false.items() if k != "quality_guard"} == omitted


@pytest.mark.asyncio
async def test_predict_refuses_the_field_and_accepts_the_default(monkeypatch):
    response = await _call(monkeypatch, FakeV11(), "/predict", {"text": "Hi.", "quality_guard": False}, model="v1.1")
    assert response.status_code == 422 and response.json()["code"] == "quality_guard_stream_only"
    assert TTSRequest(text="Hi.").quality_guard is True
