"""turbo/engine through flash/common/build.py: the program's name and flags (no -march anywhere), the cache folder, and
the EVEX scan of tests/native/check_no_evex.py on a fake disassembly."""
import importlib.util
import re
import subprocess
from pathlib import Path

from flash.common import build

ROOT = Path(__file__).resolve().parent.parent


def test_turbo_run_is_named_by_platform_and_a_location_free_hash():
    name, units, roots, what = build.turbo_units()
    exe = build.library_name(name, units, roots, what, ("Linux", "x86_64"), exe=True)
    win = build.library_name(name, units, roots, what, ("Windows", "x86_64"), exe=True)
    assert re.fullmatch(r"turbo_run-linux-x86_64-[0-9a-f]{16}", exe)
    assert re.fullmatch(r"turbo_run-windows-x86_64-[0-9a-f]{16}\.exe", win)
    assert build._rel(str(build.TURBO / "engine")) == "./turbo/engine"


def test_no_march_and_the_program_links_without_shared():
    name, units, roots, what = build.turbo_units()
    flags = [f for _, fl in units for f in fl] + build.SYSTEMS["Linux"]["cflags"] + build._ldflags(build.SYSTEMS["Linux"], True)
    assert not [f for f in flags if f.startswith(("-march", "-mtune", "-mavx"))]
    assert "-O3" in flags and "-mf16c" in flags and "-mfma" in flags and "-shared" not in flags
    assert "-shared" in build._ldflags(build.SYSTEMS["Linux"], False)


def test_turbo_dev_is_two_units_and_the_decoder_unit_has_flashs_flags():
    name, units, roots, what = build.turbo_units("turbo_dev")
    assert name == "turbo_dev" and [u[0].name for u in units] == ["turbo_dev.cpp", "turbo_dec.cpp"]
    flags = [f for _, fl in units for f in fl] + build.SYSTEMS["Linux"]["cflags"]
    assert not [f for f in flags if f.startswith(("-march", "-mtune", "-mavx"))]
    chain_flags, dec_flags = units[0][1], units[1][1]
    assert "-mfma" in chain_flags and "-mf16c" in chain_flags
    assert "-mfma" not in dec_flags and "-mf16c" not in dec_flags            # Flash's decoder numbers are Flash's own
    assert dec_flags[:2] == build.engine_units()[1][0][1][:2]                # -std=c++17 -O3 as Flash's engine unit
    assert str(build.ENGINE) in dec_flags and str(build.KERN) in dec_flags
    exe = build.library_name(name, units, roots, what, ("Linux", "x86_64"), exe=True)
    assert re.fullmatch(r"turbo_dev-linux-x86_64-[0-9a-f]{16}", exe)


def test_no_executorch_anywhere_in_the_turbo_engine():
    """The decoder is Flash's VVDec; the ExecuTorch programs, headers and libraries are gone from the build."""
    engine = ROOT / "turbo" / "engine"
    for p in engine.iterdir():
        if p.suffix in (".h", ".cpp", ".inc"):
            for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if line.lstrip().startswith("#include"):
                    assert "executorch" not in line.lower() and "fm/stream" not in line, f"{p.name}:{n}: {line}"
    for name in ("turbo_run", "turbo_dev"):
        _, units, _, _ = build.turbo_units(name)
        assert not [f for _, fl in units for f in fl if "executorch" in f.lower() or f.startswith("-l")]


def test_the_two_engines_do_not_meet_at_link_time():
    """chain.h and Flash's engine both define Pool / File / Lin / Model: the decoder unit puts Flash's engine in an
    anonymous namespace and shows the rest of the program only turbo_dec.h."""
    engine = ROOT / "turbo" / "engine"
    dec = (engine / "turbo_dec.cpp").read_text()
    assert 'namespace {\n#include "../../flash/engine/tt_engine.cpp"' in dec
    for f in ("turbo_dev.cpp", "chain.h", "front.h", "pcm_out.h"):
        assert "flash/engine" not in (engine / f).read_text(), f


def test_turbo_has_its_own_cache_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("TONTAUBE_CACHE_DIR", str(tmp_path))
    assert build.cache_dir("turbo") == tmp_path / "turbo" and build.cache_dir() == tmp_path / "flash"


def test_vendored_sources_are_there_and_name_their_origin():
    engine = ROOT / "turbo" / "engine"
    for f in ("tt_engine.cpp", "x86_gemv.inc", "placement.h", "vvd1.cpp", "front.h", "split.h", "chain.h", "turbo_run.cpp",
              "turbo_dec.cpp", "turbo_dec.h", "turbo_dev.cpp", "pcm_out.h"):
        assert (engine / f).is_file(), f
    assert "Tontaube's own C++ engine" in (engine / "SOURCE.md").read_text()


def _evex_module():
    spec = importlib.util.spec_from_file_location("check_no_evex", ROOT / "tests" / "native" / "check_no_evex.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evex_scan_allows_only_the_avx512_namespace(monkeypatch):
    dis = "\n".join([
        "0000000000001000 <x86_avx512::gemv_q4_t<1>(Lin const&)>:",
        "    1000:\t62 f1 7c 48 28 c1    \tvmovaps %zmm1,%zmm0",
        "    1006:\tc5 f8 28 c1          \tvmovaps %xmm1,%xmm0",
        "0000000000002000 <step(int)>:",
        "    2000:\tc5 fc 28 c1          \tvmovaps %ymm1,%ymm0",
        "    2004:\t66 62 f1 7c 28 28 c1 \tvmovaps %ymm17,%ymm0",
    ])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=dis, stderr=""))
    n, evex = _evex_module().scan("fake")
    assert n == 4 and [(f, a) for f, a, _ in evex] == [("x86_avx512::gemv_q4_t<1>(Lin const&)", "1000"), ("step(int)", "2004")]
