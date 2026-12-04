"""Turbo's CPU engine from Python (turbo/cpu): thread defaults, CPU check and weights resolution without weights; the engine itself (one
sentence, voices, cancel, busy) when the weights and a C++ compiler are there, else skipped. The weights: TURBO_TEST_WEIGHTS (or
STREAM_MODEL_PATH) = a local copy of TontaubeAI/TontaubeV1.1-Turbo (its folder or cpu/), and the decoder in FLASH_MODEL_PATH or the Hugging Face
cache of TontaubeAI/TontaubeV1.1-Flash. The first run builds the engine (about a minute)."""
import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from flash.common import build
from turbo.cpu import threads as T
from turbo.cpu.engine import CpuNotSupported, EngineBusy, cpu_missing
from turbo.cpu.weights import REPO, REVISION, Weights

TEXT = "Here's your shopping list: One, Milk, Two, Eggs, and Three, Bread."


# ---------------------------------------------------------------------------------------------- no weights needed

@pytest.mark.parametrize("p,want", [(32, (6, 2, 4)), (16, (6, 2, 4)), (8, (6, 2, 4)), (7, (4, 1, 2)), (6, (3, 1, 2)), (5, (3, 1, 1)), (4, (2, 1, 1)), (2, (2, 1, 1)), (1, (2, 1, 1))])
def test_thread_defaults_by_physical_cores(p, want):
    assert T.default_threads(p) == want


def test_quota_limits_the_cores(tmp_path):
    (tmp_path / "cpu.max").write_text("400000 100000\n")
    assert T.cpu_quota(tmp_path) == 4.0
    assert T.effective_cores(16, 4.0) == 4 and T.default_threads(T.effective_cores(16, 4.0)) == (2, 1, 1)
    assert T.effective_cores(16, 10.5) == 10 and T.effective_cores(16, None) == 16 and T.effective_cores(2, 8.0) == 2 and T.effective_cores(8, 0.5) == 1
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert T.cpu_quota(tmp_path) is None


def test_quota_of_cgroup_v1(tmp_path):
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("250000\n")
    (tmp_path / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert T.cpu_quota(tmp_path) == 2.5
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    assert T.cpu_quota(tmp_path) is None


def test_physical_cores_count_hardware_threads_once(tmp_path):
    for c, core in [(0, 0), (1, 1), (2, 0), (3, 1)]:                  # cpu 0 and 2 share core 0, 1 and 3 core 1
        d = tmp_path / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "physical_package_id").write_text("0\n")
        (d / "core_id").write_text(f"{core}\n")
    assert T.physical_cores([0, 1, 2, 3], tmp_path) == 2 and T.physical_cores([0, 2], tmp_path) == 1 and T.physical_cores([0, 1, 9], tmp_path) == 3
    assert 1 <= T.physical_cores() <= (os.cpu_count() or 1)


def test_threads_override_by_environment_and_argument():
    assert T.resolve_threads(environ={"STREAM_MODEL_CPU_THREADS": "4,1,3"}) == (4, 1, 3)
    assert T.resolve_threads((3, 2, 1), environ={"STREAM_MODEL_CPU_THREADS": "4,1,3"}) == (3, 2, 1)
    assert T.resolve_threads("5, 2, 2") == (5, 2, 2)
    assert T.resolve_threads(environ={}) == T.default_threads()
    for bad in ("6,2", "6,2,0", "a,b,c", "6,2,2,2"):
        with pytest.raises(ValueError, match="STREAM_MODEL_CPU_THREADS"):
            T.parse_threads(bad)


def test_cpu_check_names_the_missing_features():
    ok = "processor : 0\nflags\t\t: fpu sse avx avx2 fma f16c bmi2\n"
    assert cpu_missing(ok, "Linux", "x86_64") == ""
    msg = cpu_missing("flags : fpu sse avx fma\n", "Linux", "x86_64")
    assert "AVX2" in msg and "F16C" in msg and "FMA" not in msg.split("needs")[0].replace("F16C", "")
    assert "x86-64 Linux" in cpu_missing(ok, "Windows", "AMD64") and "x86-64 Linux" in cpu_missing(ok, "Linux", "aarch64")


def test_weights_resolution_from_a_local_folder(tmp_path):
    cpu = tmp_path / "cpu"
    (cpu / "adapter").mkdir(parents=True)
    (cpu / "voices").mkdir()
    (cpu / "cb0.bin").write_bytes(b"x")
    for n in ("trunk", "cond", "misc", "cb2"):
        (cpu / "adapter" / f"{n}.bin").write_bytes(b"x")
    (cpu / "export.json").write_text(json.dumps({"files": {"cb0.bin": {}, "adapter/trunk.bin": {}, "adapter/cond.bin": {}, "adapter/misc.bin": {},
                                                           "adapter/cb2.bin": {}, "voices/Ann.voice.bin": {}}}))
    voices = {"Ann": {"file": "Ann.voice.bin", "code_frames": 120}, "Marcus": {"file": "Marcus.voice.bin", "code_frames": 95},
              "Bob": {"file": "Bob.voice.bin", "code_frames": 120}}
    (cpu / "voices" / "manifest.json").write_text(json.dumps({"voices": voices}))
    for n in voices:
        (cpu / "voices" / f"{n}.voice.bin").write_bytes(b"v")
    for root in (tmp_path, cpu):                                        # the repo's folder or its cpu/ folder
        w = Weights(root)
        cb0, adapter = w.cb0_and_adapter()
        assert cb0 == cpu / "cb0.bin" and adapter == cpu / "adapter"
        assert w.voice_path("ann") == cpu / "voices" / "Ann.voice.bin" and w.voice_names() == ["Ann", "Bob", "Marcus"]
        assert w.default_voice() == cpu / "voices" / "Ann.voice.bin"       # Marcus is shorter than the longest prompt: the first of the longest
        with pytest.raises(KeyError, match="presets"):
            w.voice_path("Nobody")
    with pytest.raises(FileNotFoundError, match="cb0.bin"):
        Weights(tmp_path / "nothing")


def test_weights_environment_and_pinned_revision(monkeypatch, tmp_path):
    (tmp_path / "cb0.bin").write_bytes(b"x")
    monkeypatch.setenv("STREAM_MODEL_PATH", str(tmp_path))
    assert Weights().local == tmp_path
    monkeypatch.delenv("STREAM_MODEL_PATH")
    assert Weights().local is None
    assert REPO == "TontaubeAI/TontaubeV1.1-Turbo" and REVISION and REVISION != "main"


def test_weights_download_asks_hugging_face_for_the_pinned_revision(monkeypatch):
    calls, cache = [], {}
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, revision=None: calls.append((repo, name, revision)) or cache.setdefault(name, "/x/" + name))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, name, revision=None: cache.get(name))
    assert Weights(None).get("cb0.bin") == Path("/x/cpu/cb0.bin") and Weights(None).get("export.json") == Path("/x/cpu/export.json")
    assert calls == [(REPO, "config.json", REVISION), (REPO, "cpu/cb0.bin", REVISION), (REPO, "cpu/export.json", REVISION)]  # config.json once per cache


def test_the_library_is_named_and_cached_like_flashs():
    name, units, roots, what = build.turbo_units("turbo_cpu")
    assert name == "turbo_cpu" and [u[0].name for u in units] == ["turbo_native.cpp", "turbo_dec.cpp"]
    flags = [f for _, fl in units for f in fl] + build.SYSTEMS["Linux"]["cflags"]
    assert not [f for f in flags if f.startswith(("-march", "-mtune", "-mavx"))] and "-mfma" in units[0][1] and "-mf16c" in units[0][1]
    assert "-mfma" not in units[1][1] and "-shared" in build._ldflags(build.SYSTEMS["Linux"], False)
    assert build.library_name(name, units, roots, what, ("Linux", "x86_64")).startswith("libturbo_cpu-linux-x86_64-")
    assert build.library_name(name, units, roots, what, ("Linux", "x86_64")).endswith(".so")


def test_prebuilt_lookup_is_the_cache_and_the_release(monkeypatch, tmp_path):
    """A library that lies in the cache folder (where a downloaded prebuilt one is put) is used without a compiler or a download."""
    monkeypatch.setenv("TONTAUBE_CACHE_DIR", str(tmp_path))
    name, units, roots, what = build.turbo_units("turbo_cpu")
    lib = build.cache_dir("turbo") / build.library_name(name, units, roots, what)
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"not really a library")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded"))
    assert build.library(name, units, roots, what, sub="turbo") == lib


def test_source_build_switch_skips_the_download(monkeypatch, tmp_path):
    monkeypatch.setenv("TONTAUBE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TURBO_BUILD_FROM_SOURCE", "1")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(RuntimeError, match="C\\+\\+17 compiler"):
        build.library(*build.turbo_units("turbo_cpu"), sub="turbo")


def test_the_wheel_carries_the_engine_sources():
    py = (Path(build.TURBO.parent) / "pyproject.toml").read_text()
    assert '"turbo*"' in py and "engine/*.cpp" in py and "engine/*.inc" in py


# ---------------------------------------------------------------------------------------------- the engine (weights + compiler)

def _weights():
    path = os.environ.get("TURBO_TEST_WEIGHTS") or os.environ.get("STREAM_MODEL_PATH")
    if not path or not (Path(path) / "cb0.bin").exists() and not (Path(path) / "cpu" / "cb0.bin").exists():
        pytest.skip("no local copy of the Turbo weights (TURBO_TEST_WEIGHTS)")
    if shutil.which("g++") is None and shutil.which("c++") is None and not list(build.cache_dir("turbo").glob("libturbo_cpu-*")):
        pytest.skip("no C++ compiler")
    flash = os.environ.get("FLASH_MODEL_PATH")
    if not flash:
        from huggingface_hub import try_to_load_from_cache
        from flash.common.stream import REPO as FLASH_REPO, REVISION as FLASH_REVISION
        p = try_to_load_from_cache(FLASH_REPO, "web/vv.bin", revision=FLASH_REVISION)
        if not isinstance(p, str):
            pytest.skip("Flash's decoder (web/vv.bin) is not in the Hugging Face cache and FLASH_MODEL_PATH is not set")
        flash = str(Path(p).parent.parent)
    return path, flash


@pytest.fixture(scope="module")
def eng(tmp_path_factory):
    path, flash = _weights()
    from turbo.cpu.engine import Engine
    e = Engine(weights=path, flash_weights=flash, threads=os.environ.get("TURBO_TEST_THREADS", "4,2,2"), voice_cache=tmp_path_factory.mktemp("voices"))
    yield e
    e.close()


def test_one_sentence_from_a_preset_voice(eng):
    x = eng.speak(TEXT, voice="Marcus" if "marcus" in [n.lower() for n in eng.weights.voice_names()] else eng.weights.voice_names()[0], seed=1)
    assert x.dtype == np.float32 and eng.sample_rate == 24000 and len(x) > 24000 * 3 and np.isfinite(x).all() and np.abs(x).max() > 0.05
    assert np.abs(x).max() < 1.0 and abs(x[-1]) < 1e-3                   # headroom, and the end fade reaches silence
    s = eng.stats
    assert s["segments"] == 1 and s["latents"] > 10 and s["pcm_samples"] == len(x) and s["rtf"] > 0 and s["kernel"] and s["end"] in ("eos", "audio marker")
    assert eng.info["threads_cb0"] == 4 and eng.info["rate"] == 24000


def test_same_seed_same_audio_other_seed_other_audio(eng):
    a, b = eng.speak("Short one.", seed=7), eng.speak("Short one.", seed=7)
    assert np.array_equal(a, b) and not np.array_equal(a, eng.speak("Short one.", seed=8))


def test_stream_comes_in_pieces_and_the_tail_is_held(eng):
    pieces = list(eng.stream(TEXT, seed=2))
    assert len(pieces) > 5 and all(p.dtype == np.float32 and p.ndim == 1 and len(p) > 0 for p in pieces)
    assert sum(len(p) for p in pieces) == eng.stats["pcm_samples"] and eng.stats["t_first_piece_s"] > 0


def test_tokens_and_latents_give_the_files_audio(eng):
    from turbo.export.ttlm import read as ttlm_read
    path = eng.weights.voice_path(eng.weights.voice_names()[1])
    t = ttlm_read(path)
    by_file = eng.speak("A voice from a file.", voice=path, seed=3)
    by_arrays = eng.speak("A voice from a file.", voice=eng.voice(tokens=t["prompt_codes"], latents=t["prompt_lat"]), seed=3)
    assert np.array_equal(by_file, by_arrays)
    assert not np.array_equal(by_file, eng.speak("A voice from a file.", voice=eng.weights.voice_names()[2], seed=3))   # another voice, another audio


def test_modes_and_arguments(eng):
    for mode in ("natural", "fast"):
        assert len(eng.speak("Hello there.", mode=mode, seed=1)) > 12000
    assert len(eng.speak("Hello there. And a second one.", mode="fast", first_segment="short", seed=1)) > 12000
    with pytest.raises(ValueError, match="mode"):
        eng.speak("x", mode="slow")
    with pytest.raises(ValueError, match="first_segment"):
        eng.speak("x", first_segment="short")
    with pytest.raises(ValueError, match="unsupported language"):
        eng.speak("Hello.", language="klingon")
    with pytest.raises(ValueError, match="nothing to say"):
        eng.speak("   ")
    assert len(eng.speak("And it still works after the errors.", seed=1)) > 12000


def test_a_second_request_while_one_runs_is_refused(eng):
    g = eng.stream(TEXT, seed=1)
    next(g)
    with pytest.raises(EngineBusy):
        next(eng.stream("Second.", seed=1))
    g.close()
    assert len(eng.speak("Free again.", seed=1)) > 12000


@pytest.mark.parametrize("mode", ["natural", "fast"])
def test_cancel_returns_quickly_and_the_next_request_is_right(eng, mode):
    text = "This is a longer text. " * 12                                # about 15 s of audio: far from done when it is cancelled
    want = eng.speak("The request after the cancel.", mode=mode, seed=5)
    worst = 0.0
    for _ in range(3):
        g = eng.stream(text, mode=mode, seed=9)
        for _ in range(3):
            next(g)
        t = time.perf_counter()
        g.close()
        worst = max(worst, time.perf_counter() - t)
        assert eng._busy.acquire(blocking=False) and not eng._busy.release()          # the engine is free
    assert worst < 0.3, f"cancel took {worst:.3f} s"
    assert np.array_equal(eng.speak("The request after the cancel.", mode=mode, seed=5), want)


def test_cancel_from_another_thread(eng):
    g = eng.stream("Another long text for the cancel. " * 10, seed=3)
    next(g)
    threading.Timer(0.05, eng.cancel).start()
    rest = list(g)                                                       # ends by itself once cancelled
    assert sum(len(p) for p in rest) < 24000 * 30 and eng.stats.get("cancelled")


def test_the_engine_refuses_a_cpu_without_the_features(monkeypatch, tmp_path):
    path, flash = _weights()
    from turbo.cpu.engine import Engine
    monkeypatch.setenv("TURBO_TEST_HIDE_CPU", "avx2")
    with pytest.raises(CpuNotSupported, match="AVX2"):
        Engine(weights=path, flash_weights=flash, threads="2,1,1", voice_cache=tmp_path)
