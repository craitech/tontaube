"""The 48 kHz upsampler's server side (tontaube/upsample.py): the settings, and the GPU per-request wrapper (with Flash's BWE on the GPU, if the
Flash weights are on this machine: FLASH_MODEL_PATH)."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tontaube import upsample

BWE_BIN = next((Path(p) / "web" / "bwe.bin" for p in (os.environ.get("FLASH_MODEL_PATH"),)
                if p and (Path(p) / "web" / "bwe.bin").exists()), None)


def test_the_upsampler_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv("STREAM_MODEL_UPSAMPLER", raising=False)
    monkeypatch.setattr("tontaube.config.STREAM_MODEL_SAMPLE_RATE", 24000)
    assert upsample.wanted() is False
    monkeypatch.setenv("STREAM_MODEL_UPSAMPLER", "1")
    assert upsample.wanted() is True
    monkeypatch.delenv("STREAM_MODEL_UPSAMPLER")
    monkeypatch.setattr("tontaube.config.STREAM_MODEL_SAMPLE_RATE", 48000)
    assert upsample.wanted() is True                                     # a 48 kHz default needs it
    monkeypatch.setenv("STREAM_MODEL_UPSAMPLER", "0")
    with pytest.raises(ValueError, match="needs the upsampler"):
        upsample.wanted()
    monkeypatch.setenv("STREAM_MODEL_UPSAMPLER", "maybe")
    with pytest.raises(ValueError, match="0 or 1"):
        upsample.wanted()


@pytest.mark.skipif(BWE_BIN is None or not torch.cuda.is_available(), reason="needs web/bwe.bin of the Flash release and a GPU (Flash's GPU upsampler is Triton)")
def test_chunks_through_the_request_wrapper_equal_the_whole_stream_at_48_khz():
    from flash.gpu.bwe import BWE

    bwe = BWE(str(BWE_BIN), device="cuda", graph=False)
    rng = np.random.default_rng(1)
    x = (0.3 * np.sin(2 * np.pi * 300 * np.arange(24000) / 24000) + 0.05 * rng.normal(size=24000)).astype(np.float32)
    want = bwe.upsample(x)
    up, got = upsample.StreamUpsampler(bwe), []
    for start in range(0, len(x), 3840):                                 # 160 ms chunks, whole 20 ms frames as the stream sends them
        out = up.push(torch.from_numpy(x[start:start + 3840])[None, None])
        if out is not None:
            got.append(out)
    got.append(up.finish())
    assert all(c.shape[-1] % 960 == 0 for c in got[:-1]) and all(c.shape[:2] == (1, 1) for c in got)
    got = torch.cat([c.reshape(-1) for c in got]).numpy()
    assert len(got) == 2 * len(x) == len(want) and np.abs(got - want).max() < 1e-5


def test_48000_is_for_the_streaming_model_only():
    import tontaube.main as app_main
    from types import SimpleNamespace

    engine = SimpleNamespace(upsampler=object(), sample_rate=24000)
    ok = app_main.TTSRequest(text="Hi.", sample_rate=48000, model="TontaubeV1.1-turbo")
    assert app_main._stream_sample_rate(ok, engine) == 48000
    base = app_main.TTSRequest(text="Hi.", sample_rate=48000)
    with pytest.raises(app_main.TTSRequestOptionError) as err:
        app_main._stream_sample_rate(base, engine)
    assert err.value.code == "sample_rate_unsupported"
    assert app_main._stream_sample_rate(app_main.TTSRequest(text="Hi."), engine) == 24000
    with pytest.raises(app_main.TTSRequestOptionError) as err:
        app_main._stream_sample_rate(ok, SimpleNamespace(upsampler=None, sample_rate=24000))
    assert err.value.code == "upsampler_unavailable"
