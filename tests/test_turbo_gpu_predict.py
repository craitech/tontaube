"""TontaubeV1.1 Turbo on the GPU behind /predict and /v1/audio/speech, with stub engines.

/predict collects Turbo's stream into one response where Turbo is named or is this server's only model (`--model turbo`), as
the CPU server does; a field the collected stream cannot honour is one coded 422, and a hint never names a model that the
same route then refuses. /v1/audio/speech maps OpenAI's model names (and none) to the model the server serves, on the GPU and
the CPU alike. Also the startup warning about CB0's quantization next to Turbo."""
import pytest

import tontaube.main as app_main
from tests.test_openai_api import _call
from tests.test_turbo_defaults import FakeV11
from tests.test_turbo_server import FakeTurbo, _post, turbo_engine  # noqa: F401
from tontaube.config import MODEL_VERSION, STREAM_MODEL_NAME

README_BODY = {"text": "Welcome to Tontaube.", "language": "english", "tag": "conversational", "format": "wav"}


async def _predict(monkeypatch, engine, body):
    return await _call(monkeypatch, engine, "/predict", body, model="v1.1")


# ---------------------------------------------------------------- /predict
@pytest.mark.asyncio
async def test_the_readme_quick_start_works_against_a_turbo_only_server(monkeypatch):
    engine = FakeV11(only=True)
    encoded = []          # soundfile is a stand-in in the tests (conftest): the audio is checked where it is encoded
    monkeypatch.setattr(app_main, "_encode_audio",
                        lambda audio, fmt, bitrate, rate: encoded.append((audio, fmt, rate)) or (b"RIFF", "audio/wav"))
    response = await _predict(monkeypatch, engine, README_BODY)
    assert response.status_code == 200, response.text
    assert engine.calls[0]["model"] == STREAM_MODEL_NAME and engine.calls[0]["language"] == "english"
    assert engine.calls[0]["tag"] == "conversational"
    body = response.json()
    assert body["sample_rate"] == 24000 and body["mime_type"] == "audio/wav" and body["audio_b64"] == "UklGRg=="
    (audio, fmt, rate), = encoded
    assert fmt == "wav" and rate == 24000
    assert 0 < len(audio) <= 3 * 480 and abs(audio).max() > 0.05          # the collected pieces, edges trimmed at most


@pytest.mark.asyncio
async def test_predict_takes_turbo_when_named_on_a_server_with_both_models(monkeypatch):
    engine = FakeV11()
    response = await _predict(monkeypatch, engine, {"text": "Hi.", "model": STREAM_MODEL_NAME, "format": "wav"})
    assert response.status_code == 200, response.text
    assert engine.calls[0]["model"] == STREAM_MODEL_NAME


@pytest.mark.asyncio
async def test_predict_passes_turbos_fields_down(monkeypatch):
    engine = FakeV11(only=True)
    body = {"text": "Hi.", "start_mode": "fast", "first_segment": "short", "seed": 7, "voice_path": "samples/Juri.mp3"}
    response = await _predict(monkeypatch, engine, body)
    assert response.status_code == 200, response.text
    call = engine.calls[0]
    assert (call["start_mode"], call["first_segment"], call["seed"]) == ("fast", "short", 7)
    assert call["voice_path"].endswith("samples/Juri.mp3")


@pytest.mark.asyncio
async def test_the_hints_are_not_circular(monkeypatch):
    engine = FakeV11(only=True)
    refused = await _predict(monkeypatch, engine, {"text": "Hi.", "model": MODEL_VERSION})
    assert refused.status_code == 422 and refused.json()["code"] == "model_not_loaded"
    assert STREAM_MODEL_NAME in refused.json()["error"]
    followed = await _predict(monkeypatch, engine, {"text": "Hi.", "model": STREAM_MODEL_NAME})   # what the hint says
    assert followed.status_code == 200, followed.text
    # a server without Turbo: the model is not loaded (not "streaming routes only", which the stream route would refuse too)
    plain = FakeV11(turbo=False)
    response = await _predict(monkeypatch, plain, {"text": "Hi.", "model": STREAM_MODEL_NAME})
    assert response.status_code == 422 and response.json()["code"] == "model_not_loaded"
    assert not plain.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("field, code", [
    ({"include_timestamps": True}, "timestamps_unsupported_turbo"),
    ({"prefix_text": "Before."}, "model_prefix_unsupported"),
    ({"voice_tokens": [[1], [1], [1], [1]]}, "model_voice_tokens_unsupported"),
    ({"vibevoice_postprocess": False}, "turbo_unsupported_field"),
    ({"mossformer2_postprocess": True}, "turbo_unsupported_field"),
    ({"sample_rate": 48000}, "sample_rate_stream_only"),
    ({"quality_guard": False}, "quality_guard_stream_only"),
    ({"first_segment": "short", "start_mode": "natural"}, "start_mode_conflict"),
])
async def test_fields_turbo_cannot_honour_on_predict_are_one_coded_422(monkeypatch, field, code):
    engine = FakeV11(only=True)
    response = await _predict(monkeypatch, engine, {"text": "Hi.", **field})
    assert response.status_code == 422 and response.json()["code"] == code, response.text
    assert not engine.calls


# ---------------------------------------------------------------- /v1/audio/speech and /v1/models
@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["tts-1", "tts-1-hd", "gpt-4o-mini-tts", None, STREAM_MODEL_NAME, "TontaubeV1.1-stream"])
async def test_openai_names_and_none_select_turbo_on_a_turbo_only_gpu_server(monkeypatch, model):
    engine = FakeV11(only=True)
    body = {"input": "Hi.", "voice": "nora", "response_format": "wav", **({"model": model} if model else {})}
    response = await _call(monkeypatch, engine, "/v1/audio/speech", body, model="v1.1")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "audio/wav" and engine.calls[0]["model"] == STREAM_MODEL_NAME


@pytest.mark.asyncio
async def test_openai_names_keep_the_base_model_where_it_is_served_and_named_models_stay_explicit(monkeypatch):
    both = FakeV11()
    for model in ("tts-1", None):
        body = {"input": "Hi.", "response_format": "pcm", **({"model": model} if model else {})}
        assert (await _call(monkeypatch, both, "/v1/audio/speech", body, model="v1.1")).status_code == 200
    assert all("model" not in call for call in both.calls)                  # the base model, as before
    body = {"model": STREAM_MODEL_NAME, "input": "Hi.", "response_format": "pcm"}
    assert (await _call(monkeypatch, both, "/v1/audio/speech", body, model="v1.1")).status_code == 200
    assert both.calls[-1]["model"] == STREAM_MODEL_NAME
    only = FakeV11(only=True)
    response = await _call(monkeypatch, only, "/v1/audio/speech", {"model": MODEL_VERSION, "input": "Hi."}, model="v1.1")
    assert response.status_code == 400 and STREAM_MODEL_NAME in response.json()["error"]["message"] and not only.calls
    plain = FakeV11(turbo=False)
    response = await _call(monkeypatch, plain, "/v1/audio/speech", {"model": STREAM_MODEL_NAME, "input": "Hi."}, model="v1.1")
    assert response.status_code == 400 and "not loaded" in response.json()["error"]["message"] and not plain.calls


@pytest.mark.asyncio
async def test_v1_models_names_turbo_on_a_turbo_only_gpu_server(monkeypatch):
    assert (await _call(monkeypatch, FakeV11(only=True), "/v1/models", model="v1.1")).json()["data"][0]["id"] == STREAM_MODEL_NAME
    assert (await _call(monkeypatch, FakeV11(), "/v1/models", model="v1.1")).json()["data"][0]["id"] == MODEL_VERSION


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["tts-1", "gpt-4o-mini-tts", None, STREAM_MODEL_NAME])
async def test_openai_names_and_none_select_turbo_on_the_cpu_server(turbo_engine, monkeypatch, model):
    fake = FakeTurbo()
    body = {"input": "Hi.", "voice": "nora", "response_format": "pcm", **({"model": model} if model else {})}
    response = await _post(monkeypatch, turbo_engine(fake), "/v1/audio/speech", body)
    assert response.status_code == 200, response.text
    assert fake.calls[0]["voice"] == "Nora"


@pytest.mark.asyncio
async def test_the_base_model_named_on_the_cpu_server_is_a_clear_400(turbo_engine, monkeypatch):
    fake = FakeTurbo()
    response = await _post(monkeypatch, turbo_engine(fake), "/v1/audio/speech", {"model": MODEL_VERSION, "input": "Hi."})
    assert response.status_code == 400 and STREAM_MODEL_NAME in response.json()["error"]["message"]
    assert not fake.calls


# ---------------------------------------------------------------- the CB0 quantization warning
def test_cb0_warning_fires_only_outside_the_measured_quantizations(tmp_path):
    from tontaube.inference import turbo_cb0_quant_warning

    models = [str(tmp_path / f"cb{cb}") for cb in range(4)]
    (tmp_path / "int4").mkdir()
    (tmp_path / "int4" / "bundle.json").write_text("{}")
    assert turbo_cb0_quant_warning("auto", models) is None                  # the released 4-bit bundle: every tier's choice
    assert turbo_cb0_quant_warning(str(tmp_path / "int4"), models) is None  # the same bundle named
    assert turbo_cb0_quant_warning("bf16", models) is None
    warning = turbo_cb0_quant_warning("int8", models)
    assert warning and "int8" in warning and "full-precision" not in warning
    (tmp_path / "int4" / "bundle.json").unlink()                            # no bundle: auto is bf16
    assert turbo_cb0_quant_warning("auto", models) is None
