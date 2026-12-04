"""TontaubeV1.1 Turbo on the CPU: the C++ chain of turbo/engine (text -> CB0 int4 -> adapter -> Flash's VibeVoice decoder ->
24 kHz PCM) as a native library (downloaded prebuilt or built with g++ on first use, see flash/common/build.py), x86-64 Linux with AVX2,
FMA and F16C.

    from turbo.cpu.engine import Engine
    eng = Engine()                                      # downloads the weights (cpu/ of the Turbo repo, Flash's vv.bin) once
    for pcm in eng.stream("Some text.", voice="Marcus", mode="fast", seed=1):
        ...                                             # float32 mono 24 kHz, the pieces as they are made (133 ms each, the first one after the lead)
    wave = eng.speak("Some text.")

One request at a time per engine (a second stream() raises EngineBusy). The request runs on a thread of its own: pieces come as they are made,
whether or not the caller has taken the previous ones. Closing the generator (or cancel() from another thread) stops it within one CB0 step.
Start modes: "natural" and "fast" (fast starts sooner: one lead latent and the pause slider, see README). Voices: a preset name, a .voice.bin, or a
Voice made from the request's voice_tokens + voice_latents; one voice at a time is in the engine, a request naming another switches it.
"""
import ctypes
import hashlib
import json
import os
import platform
import queue
import threading
import time
from pathlib import Path

import numpy as np

from flash.common.build import cache_dir, library, turbo_units
from .threads import resolve_threads
from .weights import Weights

SAMPLE_RATE = 24000
UPSAMPLED_RATE = 48000
IM_END = 151645                      # the id of <|im_end|>, which closes a header
MODES = ("natural", "fast")
NATIVE_MODE = {"natural": 0, "fast": 2}          # the library's start modes: 0 natural, (1 an earlier middle variant, not offered), 2 the lead start
_P = ctypes.POINTER
AUDIO = ctypes.CFUNCTYPE(None, ctypes.c_void_p, _P(ctypes.c_float), ctypes.c_int64)


class Sink(ctypes.Structure):
    _fields_ = [("user", ctypes.c_void_p), ("audio", AUDIO), ("cancel", _P(ctypes.c_int32))]


class EngineBusy(RuntimeError):
    """A request is running on this engine (one at a time)."""


class CpuNotSupported(RuntimeError):
    """The CPU or the system cannot run the engine (x86-64 Linux with AVX2, FMA and F16C)."""


def cpu_missing(cpuinfo=None, system=None, machine=None) -> str:
    """Why this computer cannot run the engine, "" if it can. Linux x86-64 and the flags avx2, fma and f16c in /proc/cpuinfo (which the kernel
    lists only when the CPU has the feature and the system enables it). Checked before the library is loaded: the engine's code may use all
    three anywhere, also while the library loads. The library repeats the check (CPUID, XGETBV) when it creates an engine."""
    system, machine = system or platform.system(), (machine or platform.machine()).lower()
    if system != "Linux" or machine not in ("x86_64", "amd64"):
        return f"the Turbo CPU engine runs on x86-64 Linux for now (this is {system} {machine})"
    if cpuinfo is None:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text()
        except OSError:
            return ""                                    # cannot tell: the library checks
    flags = set()
    for line in cpuinfo.splitlines():
        if line.startswith("flags"):
            flags = set(line.partition(":")[2].split())
            break
    lack = [f for f in ("avx2", "fma", "f16c") if f not in flags]
    if lack:
        return ("this CPU lacks " + ", ".join(f.upper() for f in lack) + ", which the Turbo CPU engine needs "
                "(x86-64 CPUs with AVX2, FMA and F16C: Intel Haswell 2013 and later, AMD Zen and later)")
    return ""


def engine_library() -> Path:
    """The engine's library: from the cache ($TONTAUBE_CACHE_DIR/turbo), prebuilt from the release, or built (TURBO_BUILD_FROM_SOURCE=1: never prebuilt)."""
    return library(*turbo_units("turbo_cpu"), sub="turbo")


def _load_library(path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.turbo_cpu_missing.argtypes, lib.turbo_cpu_missing.restype = [ctypes.c_char_p, ctypes.c_int], ctypes.c_int
    lib.turbo_voice_create.argtypes = [_P(ctypes.c_int32), ctypes.c_int64, _P(ctypes.c_float), ctypes.c_int64, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.turbo_voice_create.restype = ctypes.c_void_p
    lib.turbo_voice_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.turbo_voice_load.restype = ctypes.c_void_p
    lib.turbo_voice_destroy.argtypes = [ctypes.c_void_p]
    lib.turbo_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, _P(ctypes.c_int32),
                                        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.turbo_engine_create.restype = ctypes.c_void_p
    for f in (lib.turbo_engine_info, lib.turbo_engine_stats):
        f.argtypes, f.restype = [ctypes.c_void_p], ctypes.c_char_p
    lib.turbo_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.turbo_speak.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int64, _P(ctypes.c_int32), ctypes.c_int, ctypes.c_int, _P(Sink), ctypes.c_char_p, ctypes.c_int]
    lib.turbo_speak.restype = ctypes.c_int
    lib.turbo_header_ids.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, _P(ctypes.c_int32), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.turbo_header_ids.restype = ctypes.c_int
    lib.turbo_upsample.argtypes = [ctypes.c_void_p, _P(ctypes.c_float), ctypes.c_int64, _P(ctypes.c_float), ctypes.c_int64]
    lib.turbo_upsample.restype = ctypes.c_int64
    return lib


class Voice:
    """A voice for the engine: the prompt's DualCodec codes [P, 2] and its latents [Pl, 64] (the request's voice_tokens + voice_latents, or a
    .voice.bin). Made by Engine.voice(); freed with the engine or by close()."""

    def __init__(self, lib, handle, name, frames):
        self._lib, self._h, self.name, self.frames = lib, handle, name, frames

    def close(self):
        if self._h:
            self._lib.turbo_voice_destroy(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:                                # noqa: BLE001  (interpreter shutdown)
            pass


class Engine:
    def __init__(self, weights=None, flash_weights=None, threads=None, voice=None, voice_cache=None, options="", verbose=False, upsampler=False):
        """weights: a local copy of the Turbo repo (its folder or its cpu/ folder; else STREAM_MODEL_PATH, else Hugging Face at the pinned
        revision). flash_weights: a local copy of the Flash repo for the decoder (else FLASH_MODEL_PATH, else Hugging Face). threads:
        (cb0, adapter, decoder) or "6,2,4" (else STREAM_MODEL_CPU_THREADS, else 6/2/4 on 8 or more physical cores, else max(2, P - 1 - D)/1/D with D = 2 from 6 cores, 1 below). voice: the first voice (a preset name or a .voice.bin; else the
        default preset); a request without a voice uses it. voice_cache: where per-voice caches are kept (default
        $TONTAUBE_CACHE_DIR/turbo/voices). upsampler: load Flash's AP-BWE (web/bwe.bin, 32 MB) so that stream() can make 48 kHz. options: the library's "kernel=avx2 lead_ms=5 headroom_db=3.6 fade_ms=15 flow_steps=N dec_batch=3 dec_ramp=0"."""
        t0 = time.perf_counter()
        why = cpu_missing()
        if why:
            raise CpuNotSupported(why)
        self.weights = w = Weights(weights, flash_weights)
        cb0, adapter = w.cb0_and_adapter()
        vv = w.decoder()
        bwe = w.upsampler() if upsampler else None
        self.timing = {"files_s": time.perf_counter() - t0}
        self.cache_dir = Path(voice_cache) if voice_cache else cache_dir("turbo") / "voices"
        self.threads = resolve_threads(threads)
        t1 = time.perf_counter()
        self.lib = lib = _load_library(engine_library())
        self.timing["build_s"] = time.perf_counter() - t1
        err = ctypes.create_string_buffer(2048)
        if lib.turbo_cpu_missing(err, len(err)):
            raise CpuNotSupported(err.value.decode())
        first = self._voice_file(voice) if voice is not None else w.default_voice()
        arr = (ctypes.c_int32 * 3)(*self.threads)
        t2 = time.perf_counter()
        self.h = lib.turbo_engine_create(str(cb0).encode(), str(adapter).encode(), str(vv).encode(), str(bwe or "").encode(), str(first).encode(), arr, options.encode(), err, len(err))
        if not self.h:
            raise RuntimeError("the Turbo CPU engine could not start: " + err.value.decode())
        self.timing["load_s"] = time.perf_counter() - t2
        self.info = json.loads(lib.turbo_engine_info(self.h))
        self.sample_rate = self.info["rate"]
        self.upsampler = bool(self.info.get("upsampler"))
        self.stats = {}
        self._busy = threading.Lock()
        self._cancel = None
        self._voices = {}
        self._first = first
        self.timing["total_s"] = time.perf_counter() - t0
        if verbose:
            print(f"Turbo CPU engine: ready in {self.timing['total_s']:.1f} s, threads cb0/adapter/decoder {self.threads}, "
                  f"kernels {self.info['kernel']} / decoder {self.info['decoder_kernel']}", flush=True)

    # ------------------------------------------------------------------ voices
    def _voice_file(self, voice) -> Path:
        p = Path(str(voice)).expanduser()
        return p if p.is_file() else self.weights.voice_path(str(voice))

    def _cache_path(self, key: bytes) -> bytes:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return str(self.cache_dir / f"{hashlib.sha256(key).hexdigest()[:24]}.bin").encode()

    def voice(self, voice=None, *, tokens=None, latents=None) -> Voice:
        """A Voice: a preset name or a .voice.bin path (cached per engine), or tokens [P, 2] (int, DualCodec codes 0 and 1) with latents [Pl, 64]
        (float, VibeVoice scale; the request's voice_tokens + voice_latents). A Voice that is passed in comes back as it is."""
        if isinstance(voice, Voice):
            return voice
        err = ctypes.create_string_buffer(1024)
        if voice is None and tokens is None:
            voice = self._first
        if tokens is not None:
            codes = np.ascontiguousarray(tokens, np.int32)
            lat = np.ascontiguousarray(latents, np.float32)
            if codes.ndim != 2 or codes.shape[1] != 2 or lat.ndim != 2 or lat.shape[1] != 64:
                raise ValueError("voice tokens must be [P, 2] and voice latents [Pl, 64]")
            key = codes.tobytes() + lat.tobytes()
            if key in self._voices:
                return self._voices[key]
            h = self.lib.turbo_voice_create(codes.ctypes.data_as(_P(ctypes.c_int32)), len(codes), lat.ctypes.data_as(_P(ctypes.c_float)), len(lat),
                                            self._cache_path(key), err, len(err))
            name = "tokens"
        else:
            path = self._voice_file(voice)
            key = path.read_bytes()
            if key in self._voices:
                return self._voices[key]
            h = self.lib.turbo_voice_load(str(path).encode(), self._cache_path(key), err, len(err))
            name = path.name.removesuffix(".voice.bin")
        if not h:
            raise ValueError(err.value.decode())
        v = self._voices[key] = Voice(self.lib, h, name, None)
        return v

    # ------------------------------------------------------------------ requests
    def close(self):
        """Stops the engine's threads and frees its memory (not while a request runs)."""
        if getattr(self, "h", None):
            if not self._busy.acquire(blocking=False):
                raise RuntimeError("a request is running: close its stream first")
            try:
                for v in self._voices.values():
                    v.close()
                self._voices = {}
                self.lib.turbo_engine_destroy(self.h)
                self.h = None
            finally:
                self._busy.release()

    def __del__(self):
        try:
            self.close()
        except Exception:                                # noqa: BLE001
            pass

    def cancel(self):
        """Stops the running request (from another thread): its stream ends within one CB0 step."""
        c = self._cancel
        if c is not None:
            c.value = 1

    def header_ids(self, language="english", tag="conversational", controls=()) -> list:
        """The CB0 prompt header of a request: the table's tokens of "<|im_start|>LANGUAGE : TAG<|im_end|>\\n" with the ids of style-slider control tokens
        (`controls`, in the order they are to appear, as tontaube.controls renders them) put in front of the closing <|im_end|>. Pass it as
        stream(header_ids=...)."""
        buf = (ctypes.c_int32 * 64)()
        err = ctypes.create_string_buffer(1024)
        n = self.lib.turbo_header_ids(self.h, language.encode(), tag.encode(), buf, len(buf), err, len(err))
        if n < 0:
            raise ValueError(err.value.decode())
        base = list(buf[:n])
        at = len(base) - 1 - base[::-1].index(IM_END)        # the last <|im_end|>
        return base[:at] + [int(c) for c in controls] + base[at:]

    def stream(self, text, voice=None, mode="natural", seed=0, language="english", tag="conversational", first_segment="full", header_ids=None,
               sample_rate=SAMPLE_RATE):
        """Yields float32 mono PCM (24 kHz) as it is made. mode: natural | fast. voice: a Voice (Engine.voice()), a preset name, a
        .voice.bin path, or None (the engine's first voice). first_segment: "short" cuts the first text piece short (fast only).
        header_ids: the whole CB0 header of this request (header_ids(); style sliders are tokens in it), else the table's for language / tag (the
        fast start mode adds its pause slider). sample_rate: 24000, or 48000 through the upsampler (Engine(upsampler=True)): the pieces are then
        48 kHz, 2 x the samples, behind by the upsampler's look-ahead (~80 ms at the start). The end is faded out and the start cut to the first sound, as on the server; the last 15 ms of each piece are held until the next piece
        exists (the end fade needs to know the last piece). self.stats holds the request's numbers afterwards. Closing the generator cancels."""
        if mode not in MODES:
            raise ValueError(f"mode: one of {', '.join(MODES)} (not {mode!r})")
        if first_segment not in ("full", "short"):
            raise ValueError(f"first_segment: full or short (not {first_segment!r})")
        if first_segment == "short" and mode == "natural":
            raise ValueError("first_segment 'short' needs the start mode fast")
        if sample_rate not in (SAMPLE_RATE, UPSAMPLED_RATE):
            raise ValueError(f"sample_rate: {SAMPLE_RATE} or {UPSAMPLED_RATE} (not {sample_rate!r})")
        if sample_rate == UPSAMPLED_RATE and not self.upsampler:
            raise ValueError("sample_rate 48000 needs the upsampler: Engine(upsampler=True)")
        if not self.h:
            raise RuntimeError("the engine is closed")
        hdr = (ctypes.c_int32 * len(header_ids))(*header_ids) if header_ids else None
        v = self.voice(voice)
        if not self._busy.acquire(blocking=False):
            raise EngineBusy("the engine is busy: one request at a time per engine")
        cancel = ctypes.c_int32(0)
        self._cancel = cancel
        q, end, result = queue.SimpleQueue(), object(), {}

        def audio(_, x, n):
            q.put(np.ctypeslib.as_array(x, (n,)).copy())
        sink = Sink(None, AUDIO(audio), ctypes.pointer(cancel))
        t0 = time.perf_counter()

        def run():
            err = ctypes.create_string_buffer(2048)
            try:
                result["r"] = self.lib.turbo_speak(self.h, v._h, text.encode(), language.encode(), tag.encode(), NATIVE_MODE[mode], int(first_segment == "short"),
                                                   int(seed), hdr, len(header_ids or ()), sample_rate, ctypes.byref(sink), err, len(err))
                result["err"] = err.value.decode()
            except BaseException as e:                   # noqa: BLE001  (handed to the caller's thread)
                result["e"] = e
            q.put(end)
        th = threading.Thread(target=run, name="turbo-cpu-request", daemon=True)
        first = None
        try:
            th.start()
            while (piece := q.get()) is not end:
                if first is None:
                    first = time.perf_counter() - t0
                yield piece
        finally:
            cancel.value = 1                             # a closed generator stops the native request; a finished one has nothing left to stop
            th.join()
            self._cancel = None
            self._busy.release()
        if "e" in result:
            raise result["e"]
        r = result.get("r", 0)
        self.stats = json.loads(self.lib.turbo_engine_stats(self.h)) if r == 0 else {"cancelled": True}
        self.stats["t_first_piece_s"] = first
        if r == -2:
            raise EngineBusy(result["err"])
        if r < 0:
            raise ValueError(result["err"])

    def upsample(self, pcm24) -> np.ndarray:
        """The upsampler over a whole 24 kHz signal at once (float32), as one stream: what a 48 kHz request must equal over the same 24 kHz audio."""
        x = np.ascontiguousarray(pcm24, np.float32)
        out = np.zeros(2 * len(x), np.float32)
        n = self.lib.turbo_upsample(self.h, x.ctypes.data_as(_P(ctypes.c_float)), len(x), out.ctypes.data_as(_P(ctypes.c_float)), len(out))
        if n < 0:
            raise RuntimeError("the upsampler is not loaded or the engine is busy")
        return out[:n]

    def speak(self, text, **kw) -> np.ndarray:
        """The whole utterance (stream() collected)."""
        pieces = list(self.stream(text, **kw))
        return np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
