"""TontaubeV1.1 Turbo on the CPU in the server (TTS_MODEL=turbo, LITE_DEVICE=cpu): the native engine of turbo/ behind the
interface main.py uses.

The engine speaks one request at a time (turbo.cpu.engine.Engine). TurboCpuEngine keeps one or more of them
(STREAM_MODEL_ENGINES, default 1; several share the cores), each on its own worker thread, and hands each request to the
next free one; further requests wait in a queue (STREAM_MODEL_CPU_QUEUE of them, default 8; the next one is refused with
EngineBusy, status 503). Low-priority requests also wait while a high-priority one runs (tontaube.priority_gate).

The server's side of the interface (as tontaube/flash.py): generate() and generate_streaming() (which takes the request at
once, so a refusal comes before any response is sent); the pieces are float32 mono at `sample_rate`, whole 20 ms frames except
the last, append only (the engine never redraws). The route glue stays in main.py.

Style sliders (`controls`): the request's sliders are rendered by the server's own ControlCatalog (tontaube/controls.py, the sliders of
turbo/cpu/controls.json) into control-token ids and passed to the engine as `header_ids` (the table's header with the ids put in), as the GPU
path puts them into the header. `voice`: a turbo.cpu.engine.Voice, a preset name, or {"tokens", "latents"} (voice_tokens + voice_latents), made on
the worker thread. The 48 kHz upsampler: the engine's `upsampler`; a request's `sample_rate` 48000 passes through to the engine, which
hands out 48 kHz pieces. Not here: the CTC guard (none on the CPU).
"""
from __future__ import annotations

import asyncio
import os
import secrets
import threading
import time

import numpy as np

from tontaube.flash import EngineBusy, UnsupportedOption, _Pieces  # noqa: F401  (UnsupportedOption: the interface's 422)
from tontaube.logging_utils import get_logger
from tontaube.priority_gate import get_gate

logger = get_logger("turbo-cpu")

# the API's start modes are the engine's: `natural`, and `fast` (one lead latent and the pause slider token)
ENGINE_MODE = {"natural": "natural", "fast": "fast"}
QUEUE_DEFAULT = 8
FRAME_S = 0.02
CONTROLS_FILE = "controls.json"


def load_controls():
    """(ControlCatalog, {token: id}) of the style sliders (turbo/cpu/controls.json), the CPU engine's own copy of the CB0 bundle's catalog."""
    import json
    from importlib import resources

    from tontaube.controls import ControlCatalog

    raw = json.loads(resources.files("turbo.cpu").joinpath(CONTROLS_FILE).read_text())
    from tontaube.controls import ControlSpec
    catalog = ControlCatalog([ControlSpec(str(s["name"]), int(s["n_bins"]), str(s.get("description", "")), str(s.get("low_description", "")),
                                          str(s.get("high_description", ""))) for s in raw["specs"]])
    return catalog, {k: int(v) for k, v in raw["token_ids"].items()}


def control_ids(catalog, token_ids: dict, controls) -> list:
    """The ids of the request's sliders in the order the header carries them (ValueError for an unknown slider or step, as on the GPU)."""
    import re

    return [token_ids[t] for t in re.findall(r"<\|[^|]+\|>", catalog.render(controls))]


def engine_count() -> int:
    """STREAM_MODEL_ENGINES: requests served at once (one engine each; default 1)."""
    raw = (os.getenv("STREAM_MODEL_ENGINES") or "").strip()
    try:
        n = int(raw) if raw else 1
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"STREAM_MODEL_ENGINES must be a positive integer, got {raw!r}")
    return n


def queue_limit() -> int:
    """STREAM_MODEL_CPU_QUEUE: requests that may wait for an engine (default 8); the next one is refused with 503."""
    raw = (os.getenv("STREAM_MODEL_CPU_QUEUE") or "").strip()
    try:
        n = int(raw) if raw else QUEUE_DEFAULT
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"STREAM_MODEL_CPU_QUEUE must be a whole number, at least 0, got {raw!r}")
    return n


def engine_threads(n: int) -> tuple | str | None:
    """The thread counts of each of `n` engines: STREAM_MODEL_CPU_THREADS as given (it is per engine), else the defaults of the
    cores this process may use, shared equally by the engines (None: the engine's own default, one engine)."""
    from turbo.cpu import threads as T

    if os.getenv(T.ENV, "").strip() or n == 1:
        return None
    return tuple(max(1, t // n) for t in T.default_threads())


def build_engines(n: int = 1, weights: str | None = None, flash_weights: str | None = None, threads=None, upsampler: bool = False) -> list:
    """`n` Turbo CPU engines (turbo.cpu.engine.Engine). weights / flash_weights: local copies (else STREAM_MODEL_PATH /
    FLASH_MODEL_PATH, else Hugging Face). upsampler: load the 48 kHz upsampler (STREAM_MODEL_UPSAMPLER)."""
    from turbo.cpu.engine import Engine

    share = threads if threads is not None else engine_threads(n)
    return [Engine(weights=weights, flash_weights=flash_weights, threads=share, upsampler=upsampler) for _ in range(n)]


class _Job:
    def __init__(self, text, seed, language, tag, start_mode, first_segment, voice, priority, live, header_controls=None, rate=None):
        self.loop = asyncio.get_running_loop()
        self.header_controls, self.rate = header_controls, rate
        self.queue: asyncio.Queue = asyncio.Queue()
        self.text, self.language, self.tag = text, language, tag
        self.start_mode, self.first_segment, self.voice, self.live = start_mode, first_segment, voice, live
        self.seed = secrets.randbelow(2**31) if seed is None else int(seed)
        self.low = priority != "high"
        self._cancelled, self._eng, self._lock = False, None, threading.Lock()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        with self._lock:
            self._cancelled = bool(value)
            if value and self._eng is not None:     # a running request stops within one CB0 step, not at its next piece
                self._eng.cancel()

    def bind(self, eng) -> None:
        with self._lock:
            self._eng = eng
            if self._cancelled and eng is not None:
                eng.cancel()

    def put(self, item) -> None:
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, item)
        except RuntimeError:                        # event loop closed
            self.cancelled = True


class TurboCpuEngine:
    """Engines behind the interface main.py uses: generate() -> float32 audio at `sample_rate`, generate_streaming() ->
    float32 pieces to append (whole 20 ms frames except the last)."""

    can_stream = True
    controls = None             # the style-slider catalog (tontaube.controls.ControlCatalog), set in __init__
    stream_model = True         # the streaming model is the one this server loads (main's model checks)
    upsampler = None            # True when the engines have the upsampler (a request may then ask for 48 kHz; tontaube/upsample.py)
    cb0_ctc = None              # no word timestamps, no CTC guard

    def __init__(self, engines: list, max_queue: int | None = None):
        self.engines = engines
        self.sample_rate = int(engines[0].sample_rate)              # the engines are built alike
        self.max_queue = queue_limit() if max_queue is None else max_queue
        self.upsampler = True if all(getattr(e, "upsampler", False) for e in engines) else None
        self.controls, self._control_token_ids = load_controls()
        self._jobs: list[_Job] = []
        self._running: set[_Job] = set()
        self._cond = threading.Condition()
        self._stopping = False
        self._threads = [threading.Thread(target=self._work, args=(eng,), name=f"turbo-cpu-{i}", daemon=True)
                         for i, eng in enumerate(engines)]
        for thread in self._threads:
            thread.start()

    @staticmethod
    def serves_default_model() -> bool:
        """The base model is not loaded on this server; the streaming model answers every route."""
        return False

    def preset_voices(self) -> list:
        """The names of the preset voices of the engines' weights (the engines are built alike)."""
        return list(self.engines[0].weights.voice_names())

    # ------------------------------------------------------------------------------------------------ public API
    async def generate(self, text, seed=None, language="english", tag="conversational", start_mode="natural",
                       first_segment="full", voice=None, priority="low", controls=None, sample_rate=None) -> np.ndarray:
        """The whole utterance (the stream collected). controls: the request's style sliders ({name: step} or a control-token string)."""
        job = self._submit(text, seed, language, tag, start_mode, first_segment, voice, priority, live=False, controls=controls,
                           sample_rate=sample_rate)
        try:
            audio = await job.queue.get()
            if isinstance(audio, BaseException):
                raise audio
            return audio
        finally:
            job.cancelled = True

    def generate_streaming(self, text, seed=None, language="english", tag="conversational", start_mode="natural",
                           first_segment="full", voice=None, priority="low", controls=None, sample_rate=None) -> _Pieces:
        """Takes the request now (EngineBusy when the queue is full); the pieces of the utterance in order. sample_rate 48000: through the
        upsampler (pieces of 48 kHz, whole 20 ms frames of it)."""
        return _Pieces(self._submit(text, seed, language, tag, start_mode, first_segment, voice, priority, live=True, controls=controls,
                                    sample_rate=sample_rate))

    def shutdown(self) -> None:
        with self._cond:
            self._stopping = True
            for job in [*self._jobs, *self._running]:
                job.cancelled = True
            self._cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=10)
        for eng in self.engines:
            try:
                eng.close()
            except RuntimeError as exc:             # a request did not stop in time
                logger.warning("Turbo CPU engine not closed: %s", exc)
        self.engines.clear()

    # ----------------------------------------------------------------------------------------------- the workers
    def _submit(self, text, seed, language, tag, start_mode, first_segment, voice, priority, live, controls=None, sample_rate=None) -> _Job:
        if start_mode not in ENGINE_MODE:
            raise UnsupportedOption(f"start_mode must be one of {', '.join(ENGINE_MODE)}, not {start_mode!r}")
        if first_segment == "short" and start_mode == "natural":
            raise UnsupportedOption("first_segment 'short' needs the start mode fast")
        if sample_rate not in (None, self.sample_rate) and not (sample_rate == 48000 and self.upsampler):
            raise UnsupportedOption(f"sample_rate {sample_rate} is not available on this engine")
        ids = None
        if controls:
            try:
                ids = control_ids(self.controls, self._control_token_ids, controls)
            except ValueError as exc:
                raise UnsupportedOption(str(exc)) from exc
        job = _Job("\n".join(text) if isinstance(text, list) else text, seed, language, tag, start_mode, first_segment,
                   voice, priority, live, ids, sample_rate if sample_rate and sample_rate != self.sample_rate else None)
        with self._cond:
            if self._stopping:
                raise EngineBusy("the server is shutting down")
            idle = len(self._threads) - len(self._running)
            if len(self._jobs) >= max(0, idle) + self.max_queue:
                raise EngineBusy(f"the Turbo CPU engine is busy: {len(self._running)} request(s) running and "
                                 f"{len(self._jobs)} waiting (STREAM_MODEL_CPU_QUEUE={self.max_queue}); try again shortly")
            self._jobs.append(job)
            self._cond.notify()
        return job

    def _work(self, eng) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._jobs or self._stopping)
                if self._stopping:
                    return
                job = self._jobs.pop(0)
                self._running.add(job)
            try:
                if not job.cancelled:
                    self._run(eng, job)
            except Exception as exc:                # the request fails, the engine stays
                logger.exception("Turbo CPU request failed")
                job.put(exc)
            finally:
                job.bind(None)
                with self._cond:
                    self._running.discard(job)

    def _run(self, eng, job: _Job) -> None:
        gate, sr, t0, first = get_gate(), job.rate or self.sample_rate, time.perf_counter(), None
        frame, carry, collected = round(sr * FRAME_S), np.zeros(0, np.float32), []
        while job.low and gate.holds_low() and not job.cancelled:        # priority: low requests wait
            time.sleep(0.005)
        if job.cancelled:
            return
        job.bind(eng)
        extra = {}
        if job.header_controls:                      # the request's sliders: the header with their tokens
            extra["header_ids"] = eng.header_ids(job.language, job.tag, job.header_controls)
        if job.rate:
            extra["sample_rate"] = job.rate
        voice = job.voice
        if isinstance(voice, dict):                  # voice_tokens + voice_latents
            voice = eng.voice(tokens=voice["tokens"], latents=voice["latents"])
        pieces = eng.stream(job.text, voice=voice, mode=ENGINE_MODE[job.start_mode], seed=job.seed,
                            language=job.language, tag=job.tag, first_segment=job.first_segment, **extra)
        try:
            while not job.cancelled:
                while job.low and gate.holds_low() and not job.cancelled:
                    time.sleep(0.005)
                piece = next(pieces, None)
                if piece is None:
                    break
                buf = np.concatenate([carry, piece]) if len(carry) else piece
                whole = len(buf) // frame * frame
                carry = buf[whole:]
                if whole:
                    if job.live:
                        job.put(buf[:whole])
                    else:
                        collected.append(buf[:whole])
                    first = first or time.perf_counter() - t0
            else:
                return
        finally:
            pieces.close()
        if job.cancelled:
            return
        if job.live:
            if len(carry):
                job.put(carry)
            job.put(None)
        else:
            job.put(np.concatenate([*collected, carry]) if collected or len(carry) else np.zeros(0, np.float32))
        seconds, st = time.perf_counter() - t0, getattr(eng, "stats", None) or {}
        audio_s = float(st.get("audio_s") or 0.0)
        logger.info("Turbo CPU: %.2f s of audio in %.2f s (%.2fx real time)%s, start mode %s, kernels %s",
                    audio_s, seconds, audio_s / max(seconds, 1e-9),
                    f", first audio after {1e3 * first:.0f} ms (engine: {st.get('ttfa_ms') or 0:.0f} ms)"
                    if job.live and first else "", job.start_mode, st.get("kernel", "?"))


_engine: TurboCpuEngine | None = None


async def get_engine() -> TurboCpuEngine:
    global _engine
    if _engine is None:
        started = time.perf_counter()
        from tontaube.upsample import wanted

        engines = await asyncio.to_thread(build_engines, engine_count(), upsampler=wanted())
        _engine = TurboCpuEngine(engines)
        info = engines[0].info
        logger.info("TontaubeV1.1 Turbo (CPU, %s kernels, threads %s/%s/%s): %d engine(s), one request each at a time, "
                    "queue of %d, ready in %.1f s", info.get("kernel"), info.get("threads_cb0"), info.get("threads_adapter"),
                    info.get("threads_decoder"), len(engines), _engine.max_queue, time.perf_counter() - started)
    return _engine


def unload_engine() -> None:
    global _engine
    if _engine is not None:
        _engine.shutdown()
        _engine = None


def preflight() -> str:
    """Fail-fast checks before the engine loads: this CPU (x86-64 Linux, AVX2 + FMA + F16C), the settings, the native library
    (from the cache, prebuilt, or built here with a C++ compiler) and the weights (downloaded here when not local).
    Returns a one-line summary."""
    from tontaube.upsample import wanted
    from turbo.cpu import threads as T
    from turbo.cpu.engine import cpu_missing, engine_library
    from turbo.cpu.weights import Weights

    why = cpu_missing()
    if why:
        raise RuntimeError(why)
    engine_count(), queue_limit()
    threads = T.resolve_threads()
    library = engine_library()
    w = Weights()
    cb0, _ = w.cb0_and_adapter()
    w.decoder()
    if wanted():
        w.upsampler()
    w.default_voice()
    return (f"TontaubeV1.1 Turbo on the CPU: threads {'/'.join(map(str, threads))} (CB0/adapter/decoder), library {library.name}, "
            f"weights in {cb0.parent}")
