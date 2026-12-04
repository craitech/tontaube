"""The GPU serving profile (tontaube/serving_profile.py): tier selection as a pure function of memory, compute capability
and STREAM_MODEL_TIER; the settings of each tier and the release defaults; explicit settings win; nothing changes
without STREAM_MODEL_PATH or with STREAM_MODEL_TIER=off."""
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from tontaube import serving_profile as sp

GIB = sp.GIB
A10G = ("NVIDIA A10G", int(22.06 * GIB), (8, 6))
GTX1070TI = ("NVIDIA GeForce GTX 1070 Ti", int(7.92 * GIB), (6, 1))
RTX3060_6 = ("RTX 3060 Laptop", int(5.79 * GIB), (8, 6))
GTX1050TI = ("NVIDIA GeForce GTX 1050 Ti", int(3.94 * GIB), (6, 1))


def _gib(x):
    return int(x * GIB)


@pytest.mark.parametrize("gib,cc,tier", [
    (22.06, (8, 6), "full"), (79.2, (9, 0), "full"), (11.5, (8, 0), "full"), (11.49, (8, 6), "8gb"),
    (23.6, (7, 5), "8gb"), (10.9, (6, 1), "8gb"), (15.7, (7, 0), "8gb"), (7.92, (6, 1), "8gb"), (7.0, (8, 6), "8gb"),
    (6.99, (8, 6), "6gb"), (5.79, (8, 6), "6gb"), (5.5, (6, 1), "6gb"), (5.49, (7, 5), "4gb"), (3.94, (6, 1), "4gb"),
    (3.75, (8, 6), "4gb"),
])
def test_rule(gib, cc, tier):
    assert sp.select_tier(_gib(gib), cc) == tier
    assert sp.select_tier(_gib(gib), cc, "auto") == tier


@pytest.mark.parametrize("gib,cc", [(3.74, (8, 6)), (1.95, (6, 1)), (24.0, (5, 2)), (8.0, (3, 7))])
def test_rule_refuses(gib, cc):
    with pytest.raises(sp.TierRefused, match="STREAM_MODEL_TIER|STREAM_MODEL_PATH"):
        sp.select_tier(_gib(gib), cc)


def test_forced_tier_whatever_the_gpu():
    for tier in sp.TIERS:
        assert sp.select_tier(_gib(2.0), (5, 0), tier) == tier
    with pytest.raises(ValueError):
        sp.select_tier(_gib(8), (8, 6), "off")


def test_requested_tier_parsing():
    assert sp.requested_tier({}) == "auto"
    assert sp.requested_tier({"STREAM_MODEL_TIER": ""}) == "auto"
    assert sp.requested_tier({"STREAM_MODEL_TIER": " 8GB "}) == "8gb"
    for value in sp.TIER_CHOICES:
        assert sp.requested_tier({"STREAM_MODEL_TIER": value}) == value
    for bad in ("12gb", "on", "small"):
        with pytest.raises(ValueError, match="STREAM_MODEL_TIER"):
            sp.requested_tier({"STREAM_MODEL_TIER": bad})


def _int4_file(path: Path, source: str | None, fmt="tontaube-lite-linear-v1"):
    meta = {"format": fmt, "plan": "int4g64"}
    if source is not None:
        meta["source"] = source
    header = json.dumps({"__metadata__": meta}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


def _package(tmp_path, name="turbo_adapter", steps=24, fixed=None, int4="inside"):
    pkg = tmp_path / name
    pkg.mkdir()
    flow = {"solver": "sde", "steps": steps, "churn": 1.0, "noise_scale": 0.8, "renoise": 0.6}
    if fixed is not None:
        flow["steps_fixed"] = fixed
    (pkg / "sampler.json").write_text(json.dumps({"flow_head": flow}))
    if int4 == "inside":
        _int4_file(pkg / "adapter_int4.safetensors", name)
    elif int4 == "next_to":
        _int4_file(tmp_path / f"{name}_int4.safetensors", name)
    return pkg


def _env(pkg, **extra):
    env = {"STREAM_MODEL_PATH": str(pkg), "TTS_BACKEND": "lite"}
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _applied(env, gpu):
    sp.apply(env, probe=lambda _e: gpu, log=lambda _msg: None)
    return env


COMMON = {"STREAM_MODEL_FIRST_SEGMENT": "short", "STREAM_MODEL_FLOW_STEPS": "16", "STREAM_MODEL_HIGH_PRIORITY": "1"}


def test_full_tier(tmp_path):
    pkg = _package(tmp_path)
    env = _applied(_env(pkg), A10G)
    assert {k: env[k] for k in COMMON} == COMMON
    assert env["LITE_DENSE_PREFILL"] == "cb0"
    assert env["TTS_CAPACITY_PROFILE"] == "low-vram" and env["STREAM_MODEL_PROMPT_GRAPHS"] == "1"
    for absent in ("STREAM_MODEL_QUANT", "LITE_DENSE_PREFILL_TRANSPOSE", "STREAM_MODEL_ONLY", "MAX_INFLIGHT_REQUESTS",
                   "STREAM_MODEL_BATCH", "STREAM_MODEL_MAX_VOICES", "LITE_VIBEVOICE_ENCODER_OFFLOAD"):
        assert absent not in env, absent
    assert sp.ACTIVE.tier == "full"


def test_8gb_tier_on_pascal(tmp_path):
    pkg = _package(tmp_path)
    env = _applied(_env(pkg), GTX1070TI)
    assert {k: env[k] for k in COMMON} == COMMON
    assert env["LITE_DENSE_PREFILL"] == "transient" and env["LITE_DENSE_PREFILL_TRANSPOSE"] == "1"
    assert env["STREAM_MODEL_QUANT"] == str(pkg / "adapter_int4.safetensors")
    assert env["STREAM_MODEL_MAX_VOICES"] == "16" and env["STREAM_MODEL_PROMPT_GRAPHS"] == "1"
    assert env["TTS_CAPACITY_PROFILE"] == "low-vram"
    assert "STREAM_MODEL_ONLY" not in env and "MAX_INFLIGHT_REQUESTS" not in env


def test_8gb_tier_with_tensor_cores_has_no_transpose(tmp_path):
    env = _applied(_env(_package(tmp_path)), ("RTX 3070", _gib(7.79), (8, 6)))
    assert env["LITE_DENSE_PREFILL"] == "transient" and "LITE_DENSE_PREFILL_TRANSPOSE" not in env


def test_6gb_tier(tmp_path):
    env = _applied(_env(_package(tmp_path)), RTX3060_6)
    assert env["TTS_CAPACITY_PROFILE"] == "minimal" and env["MAX_INFLIGHT_REQUESTS"] == "1"
    assert env["STREAM_MODEL_BATCH"] == "1" and env["STREAM_MODEL_MAX_VOICES"] == "8"
    assert env["STREAM_MODEL_PROMPT_GRAPHS"] == "0" and env["LITE_DENSE_PREFILL"] == "transient"
    assert "STREAM_MODEL_ONLY" not in env


@pytest.mark.parametrize("gib,graphs", [(5.5, "0"), (6.49, "0"), (6.5, "1"), (6.99, "1")])
def test_6gb_tier_prompt_graphs_by_memory(tmp_path, gib, graphs):
    lines = []
    env = _env(_package(tmp_path))
    sp.apply(env, probe=lambda _e: ("card", _gib(gib), (6, 1)), log=lines.append)
    assert sp.ACTIVE.tier == "6gb" and env["STREAM_MODEL_PROMPT_GRAPHS"] == graphs
    assert (">= 6.5 GiB" if graphs == "1" else "< 6.5 GiB") in lines[0]


def test_4gb_tier_and_its_log(tmp_path):
    pkg = _package(tmp_path)
    lines = []
    env = _env(pkg)
    sp.apply(env, probe=lambda _e: GTX1050TI, log=lines.append)
    assert env["STREAM_MODEL_PROMPT_GRAPHS"] == "0" and env["STREAM_MODEL_ONLY"] == "1"
    assert env["LITE_VIBEVOICE_ENCODER_OFFLOAD"] == "1" and env["STREAM_MODEL_VOICE_EMPTY_CACHE"] == "1"
    assert env["LITE_DENSE_PREFILL"] == "transient" and env["LITE_DENSE_PREFILL_TRANSPOSE"] == "1"
    assert env["TTS_CAPACITY_PROFILE"] == "minimal" and env["MAX_INFLIGHT_REQUESTS"] == "1"
    (text,) = lines
    assert "tier 4gb" in text and "chosen by the rule" in text and "GTX 1050 Ti" in text
    assert "serves the streaming model (TontaubeV1.1-turbo) only" in text and "model_not_loaded" in text
    for name in env:
        if name not in ("STREAM_MODEL_PATH", "TTS_BACKEND"):
            assert f"{name}={env[name]}" in text, name


@pytest.mark.parametrize("gib,cc,dtype,want", [
    (3.94, (6, 1), None, "transient"), (3.89, (6, 1), None, "off"), (3.89, (7, 5), None, "transient"),
    (3.84, (7, 5), None, "off"), (3.89, (8, 6), "fp32", "off"), (3.89, (6, 1), "bf16", "transient"),
])
def test_4gb_tier_transient_scratch_by_memory(tmp_path, gib, cc, dtype, want):
    extra = {} if dtype is None else {"LITE_DENSE_PREFILL_DTYPE": dtype}
    lines = []
    env = _env(_package(tmp_path), **extra)
    sp.apply(env, probe=lambda _e: ("card", _gib(gib), cc), log=lines.append)
    assert sp.ACTIVE.tier == "4gb" and env["LITE_DENSE_PREFILL"] == want
    if want == "off":
        assert "no transient scratch" in lines[0]


def test_explicit_settings_win_and_blank_counts_as_unset(tmp_path):
    pkg = _package(tmp_path)
    lines = []
    env = _env(pkg, LITE_DENSE_PREFILL="off", STREAM_MODEL_FIRST_SEGMENT="full", STREAM_MODEL_FLOW_STEPS="24",
               STREAM_MODEL_QUANT="bf16", STREAM_MODEL_PROMPT_GRAPHS="", TTS_CAPACITY_PROFILE=" ")
    sp.apply(env, probe=lambda _e: GTX1070TI, log=lines.append)
    assert env["LITE_DENSE_PREFILL"] == "off" and env["STREAM_MODEL_FIRST_SEGMENT"] == "full"
    assert env["STREAM_MODEL_FLOW_STEPS"] == "24" and env["STREAM_MODEL_QUANT"] == "bf16"
    assert env["STREAM_MODEL_PROMPT_GRAPHS"] == "1" and env["TTS_CAPACITY_PROFILE"] == "low-vram"
    assert re.search(r"LITE_DENSE_PREFILL=off +set in the environment, kept \(the 8gb tier sets transient\)", lines[0])


def test_forced_tier_is_logged_with_the_rule(tmp_path):
    lines = []
    env = _env(_package(tmp_path), STREAM_MODEL_TIER="4gb")
    sp.apply(env, probe=lambda _e: A10G, log=lines.append)
    assert env["STREAM_MODEL_ONLY"] == "1"
    assert "STREAM_MODEL_TIER=4gb, forced" in lines[0] and "the rule gives full on this GPU" in lines[0]


def test_nothing_without_the_streaming_model():
    """A server of the default model alone (no STREAM_MODEL_PATH) is untouched: no GPU probe, no setting."""
    def probe(_e):
        raise AssertionError("no probe without STREAM_MODEL_PATH")

    for env in ({}, {"STREAM_MODEL_PATH": ""}, {"STREAM_MODEL_PATH": "  ", "STREAM_MODEL_TIER": "8gb"}):
        before = dict(env)
        assert sp.apply(env, probe=probe, log=lambda _m: None) is None
        assert env == before


def test_off_restores_every_default(tmp_path):
    lines = []
    env = _env(_package(tmp_path), STREAM_MODEL_TIER="off")
    before = dict(env)

    def probe(_e):
        raise AssertionError("no probe with STREAM_MODEL_TIER=off")

    profile = sp.apply(env, probe=probe, log=lines.append)
    assert env == before and profile.tier is None and "STREAM_MODEL_TIER=off" in lines[0]


def test_no_profile_without_a_cuda_gpu_or_on_vllm(tmp_path):
    pkg = _package(tmp_path)
    for env, gpu in ((_env(pkg), None), (_env(pkg, TTS_BACKEND="vllm"), A10G)):
        before = dict(env)
        profile = sp.apply(env, probe=lambda _e, g=gpu: g, log=lambda _m: None)
        assert profile.tier is None and env == before


def test_refusal_below_the_smallest_tier(tmp_path):
    env = _env(_package(tmp_path))
    with pytest.raises(sp.TierRefused, match="3.75 GiB"):
        sp.apply(env, probe=lambda _e: ("GT 1030", _gib(1.95), (6, 1)), log=lambda _m: None)
    env = _env(_package(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path), STREAM_MODEL_TIER="4gb")
    assert sp.apply(env, probe=lambda _e: ("GT 1030", _gib(1.95), (6, 1)), log=lambda _m: None).tier == "4gb"


def test_int4_adapter_next_to_the_package(tmp_path):
    pkg = _package(tmp_path, int4="next_to")
    env = _applied(_env(pkg), GTX1070TI)
    assert env["STREAM_MODEL_QUANT"] == str(tmp_path / "turbo_adapter_int4.safetensors")


def test_int4_adapter_of_another_package_is_refused(tmp_path):
    pkg = _package(tmp_path, name="vv_adapter_multi_s200000", int4=None)
    _int4_file(pkg / "adapter_int4.safetensors", "turbo_adapter")
    lines = []
    env = _env(pkg)
    sp.apply(env, probe=lambda _e: GTX1070TI, log=lines.append)          # 8gb: falls back to the bf16 adapter
    assert "STREAM_MODEL_QUANT" not in env
    assert "made from 'turbo_adapter', not from this package" in lines[0]
    assert "the bf16 adapter is used" in lines[0]
    with pytest.raises(sp.TierRefused, match="int4 adapter, which is missing"):
        sp.apply(_env(pkg), probe=lambda _e: RTX3060_6, log=lambda _m: None)   # 6gb: no room for bf16


def test_int4_adapter_missing(tmp_path):
    pkg = _package(tmp_path, int4=None)
    with pytest.raises(sp.TierRefused, match="adapter_int4.safetensors"):
        sp.apply(_env(pkg), probe=lambda _e: GTX1050TI, log=lambda _m: None)
    env = _applied(_env(pkg, STREAM_MODEL_QUANT="bf16"), GTX1050TI)      # forced bf16: no refusal
    assert env["STREAM_MODEL_QUANT"] == "bf16" and env["STREAM_MODEL_ONLY"] == "1"
    _int4_file(pkg / "adapter_int4.safetensors", "x", fmt="safetensors-plain")
    with pytest.raises(sp.TierRefused):
        sp.apply(_env(pkg), probe=lambda _e: GTX1050TI, log=lambda _m: None)


@pytest.mark.parametrize("steps,fixed,want", [(24, None, "16"), (24, False, "16"), (24, True, None), (16, None, None),
                                              (12, None, None), (32, None, "16")])
def test_flow_steps_release_default(tmp_path, steps, fixed, want):
    env = _applied(_env(_package(tmp_path, steps=steps, fixed=fixed)), A10G)
    assert env.get("STREAM_MODEL_FLOW_STEPS") == want


def test_cb0_weights_note(tmp_path):
    (tmp_path / "int4").mkdir()
    (tmp_path / "int4" / "bundle.json").write_text("{}")
    assert sp.cb0_weights({"MODEL_PATH": str(tmp_path)}).startswith("int4")
    assert sp.cb0_weights({}).startswith("int4")
    assert sp.cb0_weights({"MODEL_PATH": str(tmp_path / "int4")}).startswith("bf16")
    assert sp.cb0_weights({"LITE_QUANT": "bf16"}) == "LITE_QUANT=bf16"


def _config_in_subprocess(env, gpu):
    """Import tontaube.config in a fresh process with the GPU probe replaced; return what the server would read."""
    code = (
        "import json, os, tontaube.serving_profile as sp\n"
        f"sp.probe_gpu = lambda environ: {gpu!r}\n"
        "import tontaube.config as c\n"
        "cfg = c.ServerConfig()\n"
        "print(json.dumps({'profile': c.CAPACITY_PROFILE_NAME, 'first': cfg.stream_model_first_segment,"
        " 'steps': cfg.stream_model_flow_steps, 'prio': cfg.stream_model_high_priority,"
        " 'inflight': cfg.max_inflight_requests, 'graphs': cfg.stream_model_prompt_graphs,"
        " 'only': cfg.stream_model_only, 'voices': cfg.stream_model_max_voices, 'quant': cfg.stream_model_quant,"
        " 'dense': os.environ.get('LITE_DENSE_PREFILL'), 'tier': c.SERVING_PROFILE and c.SERVING_PROFILE.tier}))\n"
    )
    root = Path(__file__).resolve().parent.parent
    full_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""), "PYTHONPATH": str(root),
                "HF_HUB_OFFLINE": "1", **env}
    out = subprocess.run([sys.executable, "-c", code], env=full_env, capture_output=True, text=True, cwd=root,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1]), out.stderr


def test_config_reads_the_profile_before_its_own_defaults(tmp_path):
    """The profile runs at the import of tontaube.config, before the module-level TTS_CAPACITY_PROFILE and before any
    ServerConfig: the 6gb tier's settings reach the config the server builds."""
    pkg = _package(tmp_path)
    got, log = _config_in_subprocess({"STREAM_MODEL_PATH": str(pkg)}, RTX3060_6)
    assert got == {"profile": "minimal", "first": "short", "steps": 16, "prio": True, "inflight": 1, "graphs": False,
                   "only": False, "voices": 8, "quant": str(pkg / "adapter_int4.safetensors"), "dense": "transient",
                   "tier": "6gb"}
    assert "GPU serving profile: tier 6gb" in log


def test_config_defaults_without_the_profile(tmp_path):
    """No STREAM_MODEL_PATH, or STREAM_MODEL_TIER=off: the config's own defaults, as before the profile."""
    before = {"profile": "low-vram", "first": "full", "steps": None, "prio": False, "inflight": 2, "graphs": True,
              "only": False, "voices": 32, "quant": "bf16", "dense": None}
    got, log = _config_in_subprocess({}, A10G)
    assert got == {**before, "tier": None} and "GPU serving profile" not in log
    got, log = _config_in_subprocess({"STREAM_MODEL_PATH": str(_package(tmp_path)), "STREAM_MODEL_TIER": "off"}, A10G)
    assert got == {**before, "tier": None} and "STREAM_MODEL_TIER=off" in log


def test_flash_server_ignores_a_stray_stream_model_path(tmp_path):
    """TTS_MODEL=flash: no serving profile (a Flash server loads none of what it tunes), the environment stays as
    set, one log line says so, and a path or GPU that would refuse a tier does not break the server's import."""
    pkg = _package(tmp_path)
    got, log = _config_in_subprocess({"TTS_MODEL": "flash", "STREAM_MODEL_PATH": str(pkg)}, RTX3060_6)
    assert got["tier"] is None and got["dense"] is None and got["voices"] == 32 and got["quant"] == "bf16"
    assert "GPU serving profile" not in log and "STREAM_MODEL_PATH is ignored" in log
    assert log.count("STREAM_MODEL_PATH is ignored") == 1
    tiny = ("tiny", 2 * 1024 ** 3, (6, 1))
    got, log = _config_in_subprocess({"TTS_MODEL": "flash", "STREAM_MODEL_PATH": str(tmp_path / "missing")}, tiny)
    assert got["tier"] is None and "STREAM_MODEL_PATH is ignored" in log
    got, log = _config_in_subprocess({"TTS_MODEL": "flash"}, A10G)
    assert got["tier"] is None and "ignored" not in log
