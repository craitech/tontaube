"""Turbo's decoder decodes several latents per weight pass (tdec_step_n) with the same bits as one latent per call, for
every group size, uneven splits, and after loading a saved state. Needs the decoder weights (web/vv.bin of
TontaubeAI/TontaubeV1.1-Flash): set TURBO_VV_BIN, or the test is skipped."""
import os
import platform
import subprocess
from pathlib import Path

import pytest

from flash.common import build

ROOT = Path(__file__).resolve().parent.parent


def test_step_n_is_bit_identical_to_one_latent_per_call(tmp_path):
    vv = os.environ.get("TURBO_VV_BIN", "")
    if not vv or not Path(vv).is_file():
        pytest.skip("TURBO_VV_BIN (web/vv.bin of TontaubeAI/TontaubeV1.1-Flash) not set")
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        pytest.skip("Turbo's CPU decoder is Linux x86-64 for now")
    cxx = build.compiler(build.SYSTEMS["Linux"])
    _, units, _, _ = build.turbo_units("turbo_dev")
    dec_src, dec_flags = units[1]
    exe = tmp_path / "turbo_dec_batch_test"
    cmd = [cxx, *dec_flags, *build.SYSTEMS["Linux"]["cflags"], "-I", str(ROOT / "turbo" / "engine"),
           str(ROOT / "tests" / "native" / "turbo_dec_batch_test.cpp"), str(dec_src), "-o", str(exe), "-lpthread"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run([str(exe), vv, "2"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "DIFFERENT" not in r.stdout and "identical" in r.stdout
