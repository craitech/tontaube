"""STREAM_MODEL_ONLY, LITE_VIBEVOICE_ENCODER_OFFLOAD, STREAM_MODEL_VOICE_EMPTY_CACHE: the low-memory switches of the
streaming model's server (all off by default)."""
import asyncio
import contextlib
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
import torch

import tontaube.main as app_main
from tontaube.config import MODEL_VERSION, STREAM_MODEL_NAME, ServerConfig
from tontaube.inference import TTSEngine
from tontaube.main import TTSRequest, _model_error, create_app

SWITCHES = ("STREAM_MODEL_ONLY", "LITE_VIBEVOICE_ENCODER_OFFLOAD", "STREAM_MODEL_VOICE_EMPTY_CACHE")


def test_switches_default_off_and_parse(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    cfg = ServerConfig()
    assert (cfg.stream_model_only, cfg.lite_vibevoice_encoder_offload, cfg.stream_model_voice_empty_cache) == (
        False, False, False)
    assert TTSEngine(cfg).serves_default_model()
    for name in SWITCHES:
        monkeypatch.setenv(name, "1")
    cfg = ServerConfig()
    assert (cfg.stream_model_only, cfg.lite_vibevoice_encoder_offload, cfg.stream_model_voice_empty_cache) == (
        True, True, True)
    assert not TTSEngine(cfg).serves_default_model()
    for name in SWITCHES:
        monkeypatch.setenv(name, "0")
    cfg = ServerConfig()
    assert (cfg.stream_model_only, cfg.lite_vibevoice_encoder_offload, cfg.stream_model_voice_empty_cache) == (
        False, False, False)


# ---------------------------------------------------------------- TTSEngine.load
@contextlib.contextmanager
def _no_models(bundled_adapter=False):
    """Every loader TTSEngine.load calls, stubbed (as test_vv_adapter.no_models), with the calls recorded."""
    runtime = SimpleNamespace(dualcodec="dc", w2vbert="w2v", vibevoice="vv")
    calls = SimpleNamespace(engines=None, vibevoice=None, prompt=0, decoder=MagicMock(spec=torch.nn.Module),
                            stream=AsyncMock())
    dc = MagicMock()
    dc.model.dac.decoder = calls.decoder
    dc.model.to.return_value = dc.model                     # the fp16 cast on a GPU keeps the model object

    async def engines(config, paths, tokenizers):
        calls.engines = (list(paths), len(tokenizers))
        return [MagicMock() for _ in paths]

    def vibevoice(path, **kwargs):
        calls.vibevoice = kwargs
        return SimpleNamespace(device=torch.device("cpu"))

    def prompt(self, *args):
        calls.prompt += 1
        return [1], [[1]] * 3

    with patch("tontaube.inference.resolve_codebook_model_paths", return_value=[f"/models/cb{i}" for i in range(4)]), \
            patch("tontaube.inference.resolve_runtime_model_paths", return_value=runtime), \
            patch("tontaube.inference.read_codebook_metadata", side_effect=lambda p: (int(p[-1]), 4)), \
            patch("tontaube.inference.load_tokenizer", return_value=MagicMock()), \
            patch("tontaube.inference.ControlCatalog.load", return_value=None), \
            patch("tontaube.inference.get_dc_inference", return_value=dc), \
            patch("tontaube.inference.load_recognizer", return_value=None), \
            patch.object(TTSEngine, "_encode_default_prompt", prompt), \
            patch.object(TTSEngine, "_slim_semantic_model"), \
            patch.object(TTSEngine, "_load_stream_model", new=calls.stream), \
            patch("tontaube.inference.build_codebook_engines", new=engines), \
            patch("tontaube.inference.load_vibevoice_tokenizer", side_effect=vibevoice), \
            patch("tontaube.inference.load_vv_adapter", side_effect=AssertionError("the default model's adapter loaded")), \
            patch("pathlib.Path.is_file", return_value=bundled_adapter), \
            patch("tontaube.inference.VVDecodeEngine", return_value=MagicMock()), \
            patch("tontaube.inference.free_memory"):
        yield calls


def _engine(monkeypatch, **env):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    engine = TTSEngine(ServerConfig())
    engine.config.enable_verbalization = False
    engine.config.backend = "lite"
    engine.config.stream_model_path = "/models/stream"
    return engine


def test_load_stream_model_only_loads_cb0_and_no_default_model_parts(monkeypatch):
    engine = _engine(monkeypatch, STREAM_MODEL_ONLY="1", LITE_VIBEVOICE_ENCODER_OFFLOAD="1")
    engine.config.vv_adapter_ckpt = "/models/vv_adapter.pt"      # ignored: the default model is not served
    with _no_models(bundled_adapter=True) as calls, patch("tontaube.inference.logger") as log:
        asyncio.run(engine.load())
    assert calls.engines == (["/models/cb0"], 1)
    assert len(engine.engines) == 1 and engine.vv_adapter is None
    assert calls.prompt == 0 and (engine.prompt_semantic, engine.prompt_acoustic) == (None, None)
    calls.decoder.to.assert_called_once_with("cpu")              # DualCodec's decoder waits in host memory
    assert calls.vibevoice == {"cpu_quant": "int8g128", "gpu_quant": "int8g128", "encoder_offload": True}
    assert any("STREAM_MODEL_ONLY" in c.args[0] for c in log.warning.call_args_list)
    calls.stream.assert_awaited_once()


def test_load_default_is_unchanged(monkeypatch):
    engine = _engine(monkeypatch)
    engine.config.stream_model_path = ""
    with _no_models() as calls:
        asyncio.run(engine.load())
    assert calls.engines == ([f"/models/cb{i}" for i in range(4)], 4)
    assert calls.prompt == 1 and len(engine.engines) == 4
    calls.decoder.to.assert_not_called()
    assert calls.vibevoice == {"cpu_quant": "int8g128", "gpu_quant": "int8g128", "encoder_offload": False}
    calls.stream.assert_not_awaited()


def test_load_vllm_backend_quantizes_nothing(monkeypatch):
    engine = _engine(monkeypatch, LITE_VIBEVOICE_ENCODER_OFFLOAD="1")
    engine.config.backend, engine.config.stream_model_path = "vllm", ""
    with _no_models() as calls, patch.object(TTSEngine, "_slim_semantic_model"):
        asyncio.run(engine.load())
    assert calls.vibevoice == {"cpu_quant": "int8g128", "gpu_quant": None, "encoder_offload": False}


def test_stream_model_only_needs_the_streaming_model(monkeypatch):
    engine = _engine(monkeypatch, STREAM_MODEL_ONLY="1")
    engine.config.stream_model_path = ""
    with _no_models(), pytest.raises(RuntimeError, match="STREAM_MODEL_PATH"):
        asyncio.run(engine.load())


def test_engine_refuses_the_default_model_when_stream_only(monkeypatch):
    engine = _engine(monkeypatch, STREAM_MODEL_ONLY="1")
    engine.vv_tokenizer, engine.stream_model = object(), object()
    with pytest.raises(ValueError, match="STREAM_MODEL_ONLY"):
        asyncio.run(engine.generate("hello"))
    with pytest.raises(ValueError, match="STREAM_MODEL_ONLY"):
        engine.encode_voice("QUJD")

    async def stream(model):
        return [chunk async for chunk in engine.generate_streaming("hello", model=model)]

    for model in (None, MODEL_VERSION):
        with pytest.raises(ValueError, match="STREAM_MODEL_ONLY"):
            asyncio.run(stream(model))


# ---------------------------------------------------------------- the API
class _StreamOnlyEngine:
    vv_tokenizer = object()
    can_stream = True        # the engines' flag for the streaming routes (TTSEngine, Flash)
    stream_model = object()
    verbalizer = None
    controls = SimpleNamespace(public_by_name={"pause": SimpleNamespace(n_bins=5)})              # start mode fast sets the slider `pause`
    config = SimpleNamespace(stream_model_start_mode="fast")

    def serves_default_model(self):
        return False

    def encode_voice(self, *args):
        raise AssertionError("encoded")


def test_model_error_names_the_unloaded_default_model():
    engine = _StreamOnlyEngine()
    for req in (TTSRequest(text="x"), TTSRequest(text="x", model=MODEL_VERSION)):
        error = _model_error(req, engine)
        assert error.code == "model_not_loaded" and STREAM_MODEL_NAME in error
    assert _model_error(TTSRequest(text="x", model=STREAM_MODEL_NAME), engine) is None
    # a server that serves both (and stand-ins without the method) are unchanged
    assert _model_error(TTSRequest(text="x"), SimpleNamespace(stream_model=None)) is None
    assert _model_error(TTSRequest(text="x"), MagicMock()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route,body", [
    ("/predict", {"text": "Hello.", "model": MODEL_VERSION}),     # no model: Turbo (tests/test_turbo_gpu_predict.py)
    ("/encode_voice", {"voice_audio_b64": "QUJD"}),
    ("/stream", {"text": "Hello.", "model": MODEL_VERSION}),
])
async def test_routes_refuse_the_default_model_with_a_code(monkeypatch, route, body):
    engine = _StreamOnlyEngine()

    async def get_engine():
        return engine

    monkeypatch.setattr(app_main, "_get_engine", get_engine)
    monkeypatch.setattr(app_main, "_unload_engine", lambda: None)
    application = create_app()
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        async with application.router.lifespan_context(application):
            response = await client.post(route, json=body)
    assert response.status_code == 422
    assert response.json()["code"] == "model_not_loaded"


# ---------------------------------------------------------------- STREAM_MODEL_VOICE_EMPTY_CACHE
@pytest.mark.parametrize("flag", [True, False])
def test_new_voice_empties_the_cache_only_with_the_flag(monkeypatch, tmp_path, flag):
    import concurrent.futures
    import threading

    import tontaube.direct.stream as ds

    voice = tmp_path / "voice.wav"
    voice.write_bytes(b"x")
    done = concurrent.futures.Future()
    done.set_result(("kv", 5))
    tts = SimpleNamespace(
        config=SimpleNamespace(stream_model_prompt_seconds=10.0, default_voice=str(voice),
                               stream_model_voice_empty_cache=flag),
        _stream_voices=OrderedDict(), _voice_prompt_lock=threading.Lock(), _voice_prompt_cache_max=4,
        stream_model=SimpleNamespace(prefix=lambda key, codes, latents: done, max_voices=4),
    )
    emptied = []
    monkeypatch.setattr(ds, "encode_voice", lambda tts, path, seconds: (np.zeros((5, 2), np.int64), None))
    monkeypatch.setattr(ds, "_warm_cb0", AsyncMock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    asyncio.run(ds.resolve_voice(tts, None, None))
    assert emptied == ([1, 1] if flag else [])                 # before and after the encode
    asyncio.run(ds.resolve_voice(tts, None, None))             # cached: nothing encoded, nothing emptied
    assert len(emptied) == (2 if flag else 0)


@pytest.mark.parametrize("flag", [True, False])
def test_voice_encode_empties_the_cache_between_its_encoders(monkeypatch, flag):
    import tontaube.direct.stream as ds

    events = []
    tts = SimpleNamespace(config=SimpleNamespace(stream_model_voice_empty_cache=flag), dc_inference="dc",
                          vv_tokenizer="vv")
    monkeypatch.setattr(ds, "load_and_prep_audio", lambda path: torch.zeros(1, 1, ds.UNIT_SAMPLES))
    monkeypatch.setattr(ds, "fit_reference_level", lambda audio: audio)
    monkeypatch.setattr(ds, "dc_encode", lambda dc, audio, n: events.append("dc") or (
        torch.zeros(1, 1, 5, dtype=torch.long), torch.zeros(1, 1, 5, dtype=torch.long)))
    monkeypatch.setattr(ds, "vv_encode", lambda vv, audio: events.append("vv") or torch.zeros(1, 3, 64))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    codes, latents = ds.encode_voice(tts, "voice.wav", 10.0)
    assert codes.shape == (5, 2) and latents.shape == (3, 64)
    assert events == (["dc", "empty", "vv"] if flag else ["dc", "vv"])
