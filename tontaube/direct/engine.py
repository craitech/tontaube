"""Worker around one DirectModel: voice-prompt prefixes, stream slots and the step loop.

A stream is fed one (CB0 code, CB0 state) pair per code frame, from any thread, and gets its VibeVoice latents
back through a callback on the worker thread. The worker owns the model and its CUDA stream. Per turn it takes
every stream that has a frame waiting, groups them by what their next frame needs (trunk only, trunk + codes,
trunk + codes + latent) and runs each group as one batch through the model's graphs. Streams whose frame ends a
latent wait for it (it is their next frame's input); the others are stepped without waiting for the device.

Voice prompts: the trunk's KV over a prompt depends on the prompt alone, so it is computed once per voice and
kept (an LRU of device tensors); starting a stream copies it into the stream's slot.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future

import numpy as np
import torch

from tontaube.direct import framing
from tontaube.direct.model import DirectModel
from tontaube.direct.package import LatentNorm
from tontaube.logging_utils import get_logger

logger = get_logger("stream-model")


class DirectStream:
    """One request's stream. feed() / finish() / abort() are thread safe.

    on_latent(t, raw) is called on the worker thread for every latent frame t (raw: float32 [64], VibeVoice's own
    scale); on_done(n_latents, error) once, after the last one.

    lead: latents [k, 64] (the model's own scale, on its device) that stand in for the stream's first k latents:
    the flow head does not run for them and on_latent is not called; they are the next frames' input as its own
    would be. record_lead: keep the stream's first n latents in that form (lead_recorded), to be another stream's
    lead.

    Segment restarts (segment_boundary(), STREAM_MODEL_SEGMENT_RESET): the stream is a chain of adapter streams
    over one decoder stream. Text segment k >= 1 starts a new adapter stream at the global code frame
    r_k = ceil(b_k / 5) * 5 (b_k: the codes before the segment). The old one runs on, into the segment's first
    frames, until it has read out every latent t < 3 r_k / 5 (its last frame is r_k); then the voice prompt's
    prefix is opened again in the slot (frame counter, code sums, CB1 input and fed-back latent zero) and frame r_k
    is run once more as the new stream's frame 0. The noise stays a function of (seed, global latent index): the
    new stream's NoiseSource starts at t_abs0 = 3 r_k / 5. The lead (lead, record_lead) belongs to the first stream
    only. on_latent gets the global latent index; s is the frame counter of the current adapter stream, g that of
    the whole request.
    """

    def __init__(self, engine: "DirectEngine", slot: int, prompt_frames: int, seed: int, on_latent, on_done,
                 lead: torch.Tensor | None = None, record_lead: int = 0, prefix_kv: torch.Tensor | None = None):
        self.lead, self.record_lead = lead, record_lead
        self.prefix_kv, self.seed = prefix_kv, seed
        self.lead_recorded: list[torch.Tensor] = []
        self.engine, self.slot, self.prompt_frames = engine, slot, prompt_frames
        self.on_latent, self.on_done = on_latent, on_done
        sampler = engine.model.sampler
        self.noise = framing.NoiseSource(seed, sampler.steps, sampler.fresh_noise)
        self.frames: deque = deque()          # (code or None, state or None), from frame self.s on
        self.s = 0                            # next code frame to run (of the current adapter stream)
        self.g = 0                            # next code frame to run (of the request: s = g - the stream's start)
        self.t_abs0 = 0                       # global index of the current adapter stream's first latent
        self.resets: deque = deque()          # (segment, r_k, b_k) not yet run, r_k increasing
        self.last_reset = 0                   # the last r_k registered (the first stream starts at 0)
        self.n_codes = 0                      # codes fed so far
        self.n_latents = 0
        self.total_frames: int | None = None  # set by finish(): global frames to run in all
        self.closed = False
        self.opened_at = time.perf_counter()
        self.first_latent_s: float | None = None

    def feed(self, code: int, state: torch.Tensor | None):
        """The next code frame: its CB0 code and the CB0 model's state at the token carrying it (None: the frame
        is given to the model as absent)."""
        with self.engine._cond:
            self.frames.append((code if state is not None else None, state))
            self.n_codes += 1
            self.engine._cond.notify()

    def segment_boundary(self, segment: int):
        """Text segment `segment` (>= 1) starts with the next code fed: register its adapter restart at
        r = ceil(b / 5) * 5 for the b codes fed so far (a restart at or before the last registered one is none)."""
        with self.engine._cond:
            b = self.n_codes
            r = -(-b // 5) * 5
            if r > self.last_reset:
                self.last_reset = r
                self.resets.append((segment, r, b))

    def finish(self):
        """No more codes: the stream ends after the last whole latent frame they cover."""
        with self.engine._cond:
            self.total_frames = framing.n_code_positions(framing.n_latents(self.n_codes))
            self.engine._cond.notify()

    def abort(self):
        with self.engine._cond:
            self.total_frames = 0
            self.frames.clear()
            self.engine._cond.notify()

    # -- worker side
    def _runnable(self) -> bool:
        if self.closed:
            return False
        if self.total_frames is not None and self.g >= self.total_frames:
            return False
        return bool(self.frames) or self.total_frames is not None

    def _ended(self) -> bool:
        return not self.closed and self.total_frames is not None and self.g >= self.total_frames


class DirectEngine:
    def __init__(self, model: DirectModel, norm: LatentNorm, name: str = "stream", max_voices: int = 32,
                 high_priority: bool = False):
        self.model, self.norm, self.name = model, norm, name
        self._mean = torch.from_numpy(norm.mean)
        self._cond = threading.Condition()
        self._free = list(range(model.max_streams))
        self._streams: list[DirectStream] = []
        self._jobs: deque = deque()
        self._voices: OrderedDict[str, tuple[torch.Tensor, int]] = OrderedDict()
        self._max_voices = self.max_voices = max_voices
        self._running = True
        self._fatal: BaseException | None = None
        torch.cuda.synchronize(model.device)     # the worker's stream must not overtake work queued so far
        # high_priority (STREAM_MODEL_HIGH_PRIORITY): the worker's kernels go first where they wait for the GPU
        # together with other streams' (the CB0 engine's)
        self._cuda_stream = torch.cuda.Stream(device=model.device, priority=-1 if high_priority else 0)
        self._thread = threading.Thread(target=self._run, name=f"direct-{name}", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ public API
    def prefix(self, key: str, codes: np.ndarray, latents: np.ndarray) -> Future:
        """Future of a voice prompt's (prefix KV, prompt frames): codes int [P, 2] (CB0, CB1), latents float32
        [Pl, 64] raw VibeVoice latents of the same audio. Cached by key."""
        fut: Future = Future()
        with self._cond:
            self._check()
            self._jobs.append((key, np.asarray(codes), np.asarray(latents, np.float32), fut))
            self._cond.notify()
        return fut

    def has_prefix(self, key: str) -> bool:
        with self._cond:
            return key in self._voices

    def open(self, prefix: tuple[torch.Tensor, int], seed: int, on_latent, on_done,
             lead: torch.Tensor | None = None, record_lead: int = 0) -> DirectStream:
        """Start a stream on a voice prompt (the result of prefix()). lead, record_lead: see DirectStream."""
        with self._cond:
            self._check()
            if not self._free:
                raise RuntimeError(f"all {self.model.max_streams} streaming-model slots are in use")
            stream = DirectStream(self, self._free.pop(), prefix[1], seed, on_latent, on_done, lead, record_lead,
                                  prefix[0])
            self._jobs.append((stream, prefix[0]))
            self._cond.notify()
        return stream

    def shutdown(self):
        with self._cond:
            self._running = False
            self._cond.notify()
        self._thread.join(timeout=10)

    def _check(self):
        if self._fatal is not None:
            raise RuntimeError(f"{self.name} engine stopped") from self._fatal

    # ------------------------------------------------------------ worker
    def _run(self):
        try:
            torch.cuda.set_device(self.model.device)
            with torch.cuda.stream(self._cuda_stream), torch.inference_mode():
                self._loop()
            exc: BaseException = RuntimeError(f"{self.name} engine was shut down")
        except BaseException as err:  # never leave callers waiting forever
            logger.exception("%s engine worker stopped", self.name)
            exc = err
        with self._cond:
            self._fatal = exc
            streams, self._streams = self._streams, []
            jobs, self._jobs = list(self._jobs), deque()
        for stream in streams:
            self._close(stream, exc)
        for job in jobs:
            if isinstance(job[0], DirectStream):
                self._close(job[0], exc)
            else:
                job[-1].set_exception(exc)

    def _loop(self):
        while True:
            with self._cond:
                while self._running and not self._jobs and not any(
                        s._runnable() or s._ended() for s in self._streams):
                    self._cond.wait()
                if not self._running:
                    return
                jobs, self._jobs = list(self._jobs), deque()
            for job in jobs:
                self._job(job)
            self._turn()

    def _job(self, job):
        if isinstance(job[0], DirectStream):
            stream, prefix = job
            self.model.open_slot(stream.slot, prefix)
            with self._cond:
                self._streams.append(stream)
            return
        key, codes, latents, fut = job
        try:
            with self._cond:
                hit = self._voices.get(key)
                if hit is not None:
                    self._voices.move_to_end(key)
            if hit is None:
                started = time.perf_counter()
                kv = self.model.build_prefix(torch.from_numpy(codes).long(),
                                             torch.from_numpy(self.norm.normalise(latents)))
                hit = (kv, int(codes.shape[0]))
                with self._cond:
                    self._voices[key] = hit
                    while len(self._voices) > self._max_voices:
                        self._voices.popitem(last=False)
                torch.cuda.current_stream().synchronize()
                logger.debug("Voice prompt prefix: %d code frames, %d tokens, %.1f ms",
                             hit[1], kv.shape[2], 1e3 * (time.perf_counter() - started))
            fut.set_result(hit)
        except Exception as exc:
            fut.set_exception(exc)

    def _turn(self):
        """One frame for every stream that has one waiting."""
        with self._cond:
            ready, ended = [], []
            for stream in self._streams:
                if stream._ended():
                    ended.append(stream)
                elif stream._runnable():
                    fed = bool(stream.frames)         # else the frame past the last code: absent
                    code, state = stream.frames.popleft() if fed else (None, None)
                    ready.append((stream, code, state, fed))
        for stream in ended:
            self._close(stream, None)
        if not ready:
            return
        groups: dict[tuple[bool, bool], list] = {}
        for item in ready:
            s = item[0].s
            t = framing.readout_latent(s)
            groups.setdefault((s >= 1, t is not None and not self._given(item[0], t)), []).append(item)
        model, mb = self.model, self.model.max_batch
        for (frame, flow), items in sorted(groups.items(), key=lambda kv: kv[0]):
            for at in range(0, len(items), mb):
                batch = items[at:at + mb]
                latents = []
                for row, (stream, code, _, _) in enumerate(batch):
                    latents.append(model.control(row, stream.slot, stream.s, stream.prompt_frames, code))
                model.step(len(batch), frame, flow, [state for _, _, state, _ in batch],
                           [stream.noise.block(t) for (stream, _, _, _), t in zip(batch, latents)] if flow else None)
                for (stream, _, _, _), t in zip(batch, latents):
                    stream.s += 1
                    stream.g += 1
                    if not flow and t is not None:           # a given lead latent: the next frame's input
                        model._last[stream.slot].copy_(stream.lead[t])
                if flow:
                    out = model._lat[:len(batch)].cpu()      # waits for the step
                    model.synchronized()
                    for (stream, _, _, _), t, own in zip(batch, latents, out):
                        if t < stream.record_lead:
                            stream.lead_recorded.append(own.clone())
                    out = out * self.norm.scale + self._mean
                    now = time.perf_counter()
                    for (stream, _, _, _), t, raw in zip(batch, latents, out):
                        if stream.first_latent_s is None:
                            stream.first_latent_s = now - stream.opened_at
                        stream.n_latents += 1
                        try:
                            stream.on_latent(stream.t_abs0 + t, raw)
                        except Exception:
                            logger.exception("stream latent callback failed")
        for stream, code, state, fed in ready:                # a frame that ends an adapter stream: the next starts
            if fed and stream.resets and stream.g - 1 == stream.resets[0][1]:
                self._restart(stream, (code, state))
        with self._cond:
            ended = [stream for stream in self._streams if stream._ended()]
        for stream in ended:
            self._close(stream, None)

    def _restart(self, stream: DirectStream, frame: tuple):
        """The stream's last frame r_k has run (and read out latent 3 r_k / 5 - 1): a new adapter stream on the voice
        prompt starts at frame r_k, which runs again as its frame 0."""
        with self._cond:
            segment, r, b = stream.resets.popleft()
        self.model.open_slot(stream.slot, stream.prefix_kv)
        sampler = self.model.sampler
        stream.t_abs0 = 3 * r // 5
        stream.noise = framing.NoiseSource(stream.seed, sampler.steps, sampler.fresh_noise, t_abs0=stream.t_abs0)
        stream.lead, stream.record_lead = None, 0             # the lead is the first stream's
        stream.s, stream.g = 0, r
        with self._cond:
            stream.frames.appendleft(frame)
            self._cond.notify()
        logger.info("Stream segment reset: segment %d, r_k %d, b_k %d, t_abs0 %d", segment, r, b, stream.t_abs0)

    @staticmethod
    def _given(stream: DirectStream, t: int) -> bool:
        return stream.lead is not None and t < stream.lead.shape[0]

    def _close(self, stream: DirectStream, error: BaseException | None):
        with self._cond:
            if stream.closed:
                return
            stream.closed = True
            if stream in self._streams:
                self._streams.remove(stream)
            self._free.append(stream.slot)
        try:
            stream.on_done(stream.n_latents, error)
        except Exception:
            logger.exception("stream end callback failed")
