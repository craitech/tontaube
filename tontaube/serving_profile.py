"""GPU serving profile of the streaming model: tiers by GPU memory, and the release defaults.

When the server loads the streaming model (STREAM_MODEL_PATH set, lite backend on a CUDA GPU), this module picks a
tier from the GPU's total memory and compute capability and fills in the settings that tier was verified with,
before anything else reads the environment (tontaube/config.py calls apply() at import). Every setting is an ordinary
environment variable that the code reads as before; the profile only fills variables that are unset or blank, so
an explicit setting always wins. The start log shows the tier and every setting in one block, each marked as
coming from the profile or kept from the environment.

STREAM_MODEL_TIER: ``auto`` (default: the rule below), ``full``, ``8gb``, ``6gb`` or ``4gb`` (that tier whatever
the GPU), or ``off``: no profile, every setting at its own default (the behaviour of the code before the profile:
first segment ``full``, the package's flow steps, no tier settings).

Rule (total memory as CUDA reports it, a little below a card's label; never a machine name):

  full  >= 11.5 GiB and compute capability >= 8.0
  8gb   >= 7.0 GiB (and cards of 11.5 GiB or more below compute capability 8.0)
  6gb   >= 5.5 GiB
  4gb   >= 3.75 GiB
  below 3.75 GiB, or compute capability below 6.0: refused (set STREAM_MODEL_TIER to force a tier, or unset
  STREAM_MODEL_PATH to serve the default model only)

Without STREAM_MODEL_PATH nothing here applies: a server of the default model alone is unchanged.
Every number is a measurement on the named GPU.
"""
from __future__ import annotations

import json
import os
import struct
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path

TIER_ENV = "STREAM_MODEL_TIER"
TIERS = ("full", "8gb", "6gb", "4gb")
TIER_CHOICES = ("auto", "off") + TIERS
GIB = 1024 ** 3
# Smallest total memory (GiB) per tier, largest first; "full" also needs FULL_MIN_CAPABILITY.
MIN_GIB = {"full": 11.5, "8gb": 7.0, "6gb": 5.5, "4gb": 3.75}
FULL_MIN_CAPABILITY = (8, 0)        # the resident bf16 copy of CB0 pays off on bf16 tensor cores (measured: CC 8.6)
MIN_CAPABILITY = (6, 0)             # Pascal: the oldest GPUs the tiers were run on (GTX 1070 Ti, CC 6.1)
TENSOR_CORE_CAPABILITY = (7, 0)     # tontaube.lite.gpu.arch: below it FMA kernels and an fp32 transient scratch
# Release default of the flow head's steps for GPU serving (measured: same quality as 24): set
# unless the package's sampler.json declares "steps_fixed": true or already takes this many steps or fewer.
FLOW_STEPS = 16
# The int4 adapter weights of a package (tontaube/lite/weights.save_linears format): inside the package, else next to it.
INT4_ADAPTER_INSIDE = "adapter_int4.safetensors"
INT4_ADAPTER_NEXT_TO = "{name}_int4.safetensors"
# The bf16 adapter costs about 0.65 GiB more than the int4 one: without the int4 file a tier falls back to bf16 only
# on a GPU of at least this much memory (the "8gb" tier's figure with the bf16 adapter: 6.6 GB peak on an 8 GB card).
BF16_ADAPTER_MIN_GIB = MIN_GIB["8gb"]
# CUDA graphs of the CB0 prompts cost about 0.6 GiB (GTX 1070 Ti, 6gb settings, 8 voices: 4712 -> 5288 MiB steady); a
# desktop display on the card took another 0.5 GiB there. Below this total memory a tier keeps them off.
PROMPT_GRAPHS_MIN_GIB = 6.5
# The transient scratch in the 4gb tier: its peak (A10G under a 4 GB cap, 8 voices) is 3654 MiB with the bf16 scratch
# (48 MiB) and 3702 MiB with the fp32 one (96 MiB, GPUs below compute capability 7.0), against 3560 MiB without it.
# The tier's own threshold (3.75 GiB) is its peak without the scratch + 0.27 GiB for the driver; the scratch keeps
# that reserve: on from these totals, else LITE_DENSE_PREFILL stays off.
TRANSIENT_4GB_MIN_GIB = {"bf16": 3.85, "fp32": 3.9}


class TierRefused(RuntimeError):
    """The GPU cannot hold the streaming model with any verified tier (or a needed file is missing)."""


@dataclass
class Setting:
    name: str
    value: str
    why: str
    kept: str | None = None          # the environment's own value, when it was set (then this one is not applied)


@dataclass
class Profile:
    requested: str
    tier: str | None
    gpu: str = ""
    settings: list[Setting] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def applied(self) -> dict[str, str]:
        return {s.name: s.value for s in self.settings if s.kept is None}

    def log_lines(self) -> list[str]:
        if self.tier is None:
            return [f"GPU serving profile: none ({'; '.join(self.notes)})"]
        how = "forced" if self.requested != "auto" else "chosen by the rule"
        lines = [f"GPU serving profile: tier {self.tier} ({TIER_ENV}={self.requested}, {how}) on {self.gpu}"]
        width = min(36, max((len(f"{s.name}={s.value}") for s in self.settings), default=0))
        for s in self.settings:
            left = f"{s.name}={s.value}" if s.kept is None else f"{s.name}={s.kept}"
            right = s.why if s.kept is None else f"set in the environment, kept (the {self.tier} tier sets {s.value})"
            lines.append(f"  {left:<{width}}  {right}")
        lines += [f"  {note}" for note in self.notes]
        lines.append(f"  {TIER_ENV}=off restores every setting's own default; any variable set in the environment wins")
        return lines


def requested_tier(environ: MutableMapping[str, str]) -> str:
    raw = (environ.get(TIER_ENV) or "auto").strip().lower()
    if raw not in TIER_CHOICES:
        raise ValueError(f"unsupported {TIER_ENV} {raw!r}; expected one of: {', '.join(TIER_CHOICES)}")
    return raw


def select_tier(total_bytes: int, capability: tuple[int, int], requested: str = "auto") -> str:
    """The tier for a GPU of `total_bytes` total memory and compute `capability` (a pure function of the three).
    A forced tier (requested != "auto") is returned as it is; "auto" follows the rule of the module docstring and
    raises TierRefused below the smallest tier."""
    if requested in TIERS:
        return requested
    if requested != "auto":
        raise ValueError(f"select_tier: requested must be auto or one of {', '.join(TIERS)}, got {requested!r}")
    gib = total_bytes / GIB
    capability = tuple(capability)
    if capability < MIN_CAPABILITY:
        raise TierRefused(
            f"the streaming model's tiers are verified from compute capability {MIN_CAPABILITY[0]}.{MIN_CAPABILITY[1]} "
            f"(Pascal) on; this GPU has {capability[0]}.{capability[1]}. Set {TIER_ENV} to one of "
            f"{', '.join(TIERS)} to try a tier anyway, or unset STREAM_MODEL_PATH to serve the default model only")
    if gib >= MIN_GIB["full"] and capability >= FULL_MIN_CAPABILITY:
        return "full"
    for tier in ("8gb", "6gb", "4gb"):
        if gib >= MIN_GIB[tier]:
            return tier
    raise TierRefused(
        f"this GPU has {gib:.2f} GiB; the streaming model needs at least {MIN_GIB['4gb']} GiB (tier 4gb: 3.48 GiB "
        f"peak measured, plus room for the driver). Unset STREAM_MODEL_PATH to serve the default model only, or set "
        f"{TIER_ENV}=4gb to try anyway")


def _safetensors_metadata(path: Path) -> dict:
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 64 * 2**20:
            raise ValueError("header too large")
        return json.loads(f.read(size)).get("__metadata__") or {}


def find_int4_adapter(package: Path) -> tuple[Path | None, list[str]]:
    """The package's int4 adapter file by the convention (inside: <package>/adapter_int4.safetensors; next to it:
    <package>_int4.safetensors), and the reasons for every candidate that was there but refused. A file whose
    metadata names another package (its "source") is refused: int4 weights of another checkpoint load without an
    error and sound wrong."""
    names = {package.name, package.resolve().name}
    problems = []
    for candidate in (package / INT4_ADAPTER_INSIDE, package.parent / INT4_ADAPTER_NEXT_TO.format(name=package.name)):
        if not candidate.is_file():
            continue
        try:
            meta = _safetensors_metadata(candidate)
        except (OSError, ValueError) as exc:
            problems.append(f"{candidate}: not a readable safetensors file ({exc})")
            continue
        if meta.get("format") != "tontaube-lite-linear-v1":
            problems.append(f"{candidate}: not a file of pre-quantized linear layers (format {meta.get('format')!r})")
            continue
        source = meta.get("source")
        if source and source not in names:
            problems.append(f"{candidate}: made from {source!r}, not from this package ({package.name!r})")
            continue
        return candidate, problems
    return None, problems


def package_sampler(package: Path) -> tuple[int | None, bool]:
    """(the package's flow-head steps, whether sampler.json declares them fixed: "steps_fixed": true)."""
    try:
        flow = json.loads((package / "sampler.json").read_text())["flow_head"]
        return int(flow["steps"]), bool(flow.get("steps_fixed", False))
    except (OSError, ValueError, KeyError, TypeError):
        return None, False


def cb0_weights(environ: MutableMapping[str, str]) -> str:
    """What CB0's weights will be (tontaube/lite resolve_lite_quant), for the log; the tiers were measured with the
    TontaubeV1.1-int4 bundle."""
    quant = (environ.get("LITE_QUANT") or "auto").strip()
    if quant != "auto":
        return f"LITE_QUANT={quant}"
    cb0 = (environ.get("CB0_MODEL_PATH") or "").strip()
    root = Path(cb0).expanduser().parent if cb0 else (Path(environ["MODEL_PATH"]).expanduser()
                                                      if (environ.get("MODEL_PATH") or "").strip() else None)
    if root is None:
        return "int4 (the TontaubeV1.1-int4 download)"
    if (root / "int4" / "bundle.json").is_file():
        return f"int4 ({root / 'int4'})"
    return (f"bf16: {root} has no int4/ bundle. The tiers are measured with the int4 bundle (TontaubeV1.1-int4); "
            f"with bf16 weights the smaller tiers do not fit")


def tier_settings(tier: str, capability: tuple[int, int], total_gib: float, package: Path,
                  environ: MutableMapping[str, str]) -> tuple[list[Setting], list[str]]:
    """The settings of `tier` on a GPU of this capability and memory for this package: [(name, value, why)], notes.
    Raises TierRefused when the tier needs the int4 adapter, it is missing and the GPU cannot take the bf16 one."""
    small = tier != "full"
    low = tier in ("6gb", "4gb")
    out: list[Setting] = []
    notes: list[str] = []

    def put(name, value, why):
        out.append(Setting(name, str(value), why))

    def unset(name):
        return not (environ.get(name) or "").strip()

    put("STREAM_MODEL_FIRST_SEGMENT", "short", "release default: a long text starts as soon as a short one "
        "(start mode fast; natural keeps the full first segment)")
    steps, fixed = package_sampler(package)
    if steps is None:
        notes.append("flow steps: the package's sampler.json is not readable here; STREAM_MODEL_FLOW_STEPS left unset")
    elif fixed:
        notes.append(f"flow steps: the package declares its {steps} steps fixed (sampler.json steps_fixed); "
                     "STREAM_MODEL_FLOW_STEPS left unset")
    elif steps <= FLOW_STEPS:
        notes.append(f"flow steps: the package's {steps} (at most {FLOW_STEPS}); STREAM_MODEL_FLOW_STEPS left unset")
    else:
        put("STREAM_MODEL_FLOW_STEPS", FLOW_STEPS, f"release default (package sampler.json: {steps})")
    put("STREAM_MODEL_HIGH_PRIORITY", 1, "release default: adapter and decoder kernels ahead of CB0's (same audio)")
    put("TTS_CAPACITY_PROFILE", "minimal" if low else "low-vram",
        "tier: KV pools for one stream" if low else "tier (the lite default)")
    if low:
        put("MAX_INFLIGHT_REQUESTS", 1, "tier: one request at a time")
        put("STREAM_MODEL_BATCH", 1, "tier: one stream per step")
    if small:
        put("STREAM_MODEL_MAX_VOICES", 8 if low else 16, "tier: voices kept on the GPU")
    if tier == "4gb":
        put("STREAM_MODEL_PROMPT_GRAPHS", 0, "tier: no CUDA graphs of CB0 prompts (about 0.6 GiB)")
    elif total_gib >= PROMPT_GRAPHS_MIN_GIB:
        put("STREAM_MODEL_PROMPT_GRAPHS", 1, f"CB0 prompts as CUDA graphs ({total_gib:.2f} GiB >= "
            f"{PROMPT_GRAPHS_MIN_GIB} GiB)")
    else:
        put("STREAM_MODEL_PROMPT_GRAPHS", 0, f"no CUDA graphs of CB0 prompts: {total_gib:.2f} GiB < "
            f"{PROMPT_GRAPHS_MIN_GIB} GiB, they cost about 0.6 GiB")
    raw_dtype = (environ.get("LITE_DENSE_PREFILL_DTYPE") or "auto").strip().lower()
    scratch = "fp32" if raw_dtype == "fp32" or (raw_dtype == "auto" and tuple(capability) < TENSOR_CORE_CAPABILITY) \
        else "bf16"
    if tier == "full":
        put("LITE_DENSE_PREFILL", "cb0", "tier: resident bf16 copy of CB0 for prompts (2.8 GiB)")
    elif tier == "4gb" and total_gib < TRANSIENT_4GB_MIN_GIB[scratch]:
        put("LITE_DENSE_PREFILL", "off", f"no transient scratch: {total_gib:.2f} GiB < "
            f"{TRANSIENT_4GB_MIN_GIB[scratch]} GiB, the {scratch} scratch would take the driver's reserve")
    else:
        put("LITE_DENSE_PREFILL", "transient", f"tier: prompts unpack each layer into one {scratch} scratch matrix"
            + (" (dtype auto: fp32 below compute capability 7.0)" if raw_dtype == "auto" and scratch == "fp32" else ""))
        if tuple(capability) < TENSOR_CORE_CAPABILITY:
            put("LITE_DENSE_PREFILL_TRANSPOSE", 1, "tier: compute capability below 7.0, the fp32 product without "
                "a transposed operand")
    if small and not unset("STREAM_MODEL_QUANT"):
        put("STREAM_MODEL_QUANT", "<the package's int4 adapter>", "tier: int4 adapter")
    elif small:
        found, problems = find_int4_adapter(package)
        notes += [f"int4 adapter refused: {p}" for p in problems]
        if found is not None:
            put("STREAM_MODEL_QUANT", str(found), "tier: int4 adapter (0.6 GiB less, faster)")
        else:
            where = (f"{package / INT4_ADAPTER_INSIDE} or "
                     f"{package.parent / INT4_ADAPTER_NEXT_TO.format(name=package.name)}")
            if total_gib < BF16_ADAPTER_MIN_GIB:
                raise TierRefused(
                    f"tier {tier} needs the package's int4 adapter, which is missing: put it at {where} (it is in the "
                    f"Hugging Face repo TontaubeAI/TontaubeV1.1-Turbo), or set STREAM_MODEL_QUANT=bf16 to try the bf16 adapter "
                    f"(about 0.65 GiB more)")
            notes.append(f"int4 adapter missing ({where}): the bf16 adapter is used (about 0.65 GiB more GPU memory)")
    if tier == "4gb":
        put("STREAM_MODEL_ONLY", 1, "tier: only the streaming model is loaded")
        put("LITE_VIBEVOICE_ENCODER_OFFLOAD", 1, "tier: VibeVoice's encoder in host memory between voice encodes")
        put("STREAM_MODEL_VOICE_EMPTY_CACHE", 1, "tier: cached GPU memory handed back around a new voice's encode")
    return out, notes


def resolve(environ: MutableMapping[str, str], gpu: tuple[str, int, tuple[int, int]] | None) -> Profile | None:
    """The profile for this environment and GPU (name, total bytes, capability), without changing anything. None
    when the streaming model is not configured (STREAM_MODEL_PATH unset or blank): nothing to do."""
    path = (environ.get("STREAM_MODEL_PATH") or "").strip()
    if not path:
        return None
    requested = requested_tier(environ)
    if requested == "off":
        return Profile(requested, None, notes=[f"{TIER_ENV}=off: every setting at its own default"])
    backend = (environ.get("TTS_BACKEND") or "lite").strip().lower()
    if backend != "lite" or gpu is None:
        return Profile(requested, None, notes=["the streaming model needs the lite backend on a CUDA GPU"])
    name, total, capability = gpu
    capability = tuple(capability)
    tier = select_tier(total, capability, requested)
    gib = total / GIB
    profile = Profile(requested, tier, gpu=f"{name}, {gib:.2f} GiB, compute capability {capability[0]}.{capability[1]}")
    settings, notes = tier_settings(tier, capability, gib, Path(path).expanduser(), environ)
    for s in settings:
        own = (environ.get(s.name) or "").strip()
        if own:
            s.kept = own
    profile.settings = settings
    if requested != "auto":
        rule = select_tier_or_none(total, capability)
        if rule != tier:
            notes.insert(0, f"forced: the rule gives {rule or 'no tier'} on this GPU")
    notes.append(f"CB0-CB3 weights: {cb0_weights(environ)}")
    only = next((s for s in settings if s.name == "STREAM_MODEL_ONLY"), None)
    if only is not None and (only.kept or only.value) == "1":
        notes.append("STREAM_MODEL_ONLY=1: this server serves the streaming model (TontaubeV1.1-turbo) only; the "
                     "default model is not loaded: requests that name it and /encode_voice are refused (422 "
                     "model_not_loaded), every other route speaks with the streaming model")
    profile.notes = notes
    return profile


def select_tier_or_none(total_bytes: int, capability: tuple[int, int]) -> str | None:
    try:
        return select_tier(total_bytes, capability)
    except TierRefused:
        return None


def probe_gpu(environ: MutableMapping[str, str]) -> tuple[str, int, tuple[int, int]] | None:
    """(name, total memory in bytes, compute capability) of the GPU the lite backend will use, or None."""
    device = (environ.get("LITE_DEVICE") or "").strip().lower()
    if device == "cpu":
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        index = int(device.split(":", 1)[1]) if device.startswith("cuda:") else 0
        props = torch.cuda.get_device_properties(index)
        return props.name, int(props.total_memory), (props.major, props.minor)
    except Exception:
        return None


ACTIVE: Profile | None = None


def apply(environ: MutableMapping[str, str] | None = None,
          probe: Callable[[MutableMapping[str, str]], tuple | None] = probe_gpu, log=None) -> Profile | None:
    """Resolve the profile and write its settings into the environment where a variable is unset or blank; log it.
    Raises TierRefused (with what to do) when no tier fits."""
    global ACTIVE
    environ = os.environ if environ is None else environ
    if not (environ.get("STREAM_MODEL_PATH") or "").strip():
        return None
    requested = requested_tier(environ)
    gpu = None if requested == "off" else probe(environ)
    profile = resolve(environ, gpu)
    if profile is None:
        return None
    for name, value in profile.applied().items():
        environ[name] = value
    if log is None:
        from tontaube.logging_utils import get_logger

        log = get_logger("config").info
    log("\n".join(profile.log_lines()))
    ACTIVE = profile
    return profile
