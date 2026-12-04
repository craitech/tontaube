"""The Turbo CPU exporters' tensor file (turbo/export/ttlm.py) and voice files (turbo/export/make_voice.py)."""
import numpy as np
import pytest

from turbo.export import make_voice, ttlm


def test_ttlm_roundtrip_and_alignment(tmp_path):
    wr = ttlm.Writer()
    tensors = {
        "a.f32": np.arange(12, dtype=np.float32).reshape(3, 4),
        "b.i8": np.arange(-5, 6, dtype=np.int8),
        "c.u8": np.frombuffer(b"frontend table\n", np.uint8),
        "d.i32": np.array([[1, 2], [3, 4]], dtype=np.int32),
        "e.f16": np.linspace(0, 1, 7, dtype=np.float16),
    }
    for name, a in tensors.items():
        wr.add(name, a)
    path = tmp_path / "t.bin"
    wr.save(path)
    raw = path.read_bytes()
    assert raw[:8] == b"TTLM0001"
    back = ttlm.read(path)
    assert list(back) == list(tensors)
    for name, a in tensors.items():
        assert back[name].dtype == a.dtype and back[name].shape == a.shape and np.array_equal(back[name], a)
    # every tensor starts on a 64-byte boundary (the engine maps the file and reads in place)
    n = len(tensors)
    for i in range(n):
        offset = int.from_bytes(raw[16 + i * 104 + 88:16 + i * 104 + 96], "little")
        assert offset % 64 == 0


def test_ttlm_rejects_unsupported_dtype():
    with pytest.raises(AssertionError):
        ttlm.Writer().add("x", np.zeros(3, dtype=np.float64))


def test_voice_file(tmp_path):
    codes = np.arange(20, dtype=np.int64).reshape(10, 2)
    lat = np.random.default_rng(0).standard_normal((6, 64)).astype(np.float32)
    out = tmp_path / "v.voice.bin"
    make_voice.write_voice(codes, lat, out)
    v = ttlm.read(out)
    assert v["prompt_codes"].dtype == np.int32 and np.array_equal(v["prompt_codes"], codes)
    assert np.array_equal(v["prompt_lat"], lat)
    with pytest.raises(AssertionError):     # 3 latents per 5 code frames
        make_voice.write_voice(codes, lat[:5], out)
