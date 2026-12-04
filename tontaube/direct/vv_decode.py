"""VibeVoice's causal streaming decode as CUDA graphs (the streaming model's last step: latents -> audio).

The decoder's eager streaming call launches about 800 small kernels per call from Python, whatever the number of
latents, on the event loop. Here the same modules run inside one CUDA graph per chunk length, replayed on a thread
of its own: a call is one launch and one read-back.

The decoder keeps the last inputs of every convolution per stream (VibeVoiceTokenizerStreamingCache: a dict of
tensors that grow during a stream's first calls). A graph needs fixed shapes, so the states live in one tensor
[slots, state size] at their final lengths, zero for a new stream. That is the same function: a causal convolution's
first call pads with zeros anyway, and a transposed convolution adds nothing for zero inputs, so a zero history
equals no history.
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from tontaube.direct.framing import LATENT_DIM

CHUNKS = (6, 3, 2, 1)             # latents per graph; a call is split into these, largest first


class _GrowingStates:
    """The decoder's own kind of cache (states by layer, growing during the first calls), to measure them."""

    def __init__(self):
        self.states: dict[str, torch.Tensor] = {}

    def get(self, layer_id: str, sample_indices):
        return self.states.get(layer_id)

    def set(self, layer_id: str, sample_indices, states: torch.Tensor):
        self.states[layer_id] = states


class _SlotStates:
    """The decoder's cache interface (get / set by layer) over the state tensor's row of the current slot."""

    def __init__(self, states: torch.Tensor, layout: dict[str, tuple[int, int, int]], slot: torch.Tensor):
        self.states, self.layout, self.slot = states, layout, slot
        self._arange = torch.arange(states.shape[1], device=states.device)
        self._row: torch.Tensor | None = None

    def begin(self):
        """Part of every graph: the flat indices of the current slot's row."""
        self._row = self.slot * self.states.shape[1] + self._arange

    def get(self, layer_id: str, sample_indices):
        at = self.layout.get(layer_id)
        if at is None:
            return None                                      # a layer without history
        offset, channels, length = at
        index = self._row[offset:offset + channels * length]
        return self.states.view(-1).index_select(0, index).reshape(1, channels, length)

    def set(self, layer_id: str, sample_indices, states: torch.Tensor):
        offset, channels, length = self.layout[layer_id]
        index = self._row[offset:offset + channels * length]
        self.states.view(-1).index_copy_(0, index, states.reshape(-1).to(self.states.dtype))


class GraphDecoder:
    """decode(frames, handle) for up to `slots` concurrent streams; open() / close() hand out the slots. The
    calls run on the decoder's own thread (decode_async from the event loop)."""

    def __init__(self, vv_tokenizer, slots: int, chunks: tuple[int, ...] = CHUNKS, high_priority: bool = False):
        self.vv = vv_tokenizer
        self.device = vv_tokenizer.device
        self.dtype = getattr(vv_tokenizer, "_tontaube_dtype", torch.bfloat16)
        self.chunks = tuple(sorted(set(chunks) | {1}, reverse=True))
        self._lock = threading.Lock()                        # one call at a time (shared buffers)
        self._free = list(range(slots))
        self._uses = [0] * slots
        self._index = torch.zeros(1)                         # the cache interface's sample index, unused
        with torch.inference_mode():
            self._layout, size = self._measure()
            self._states = torch.zeros(slots + 1, size, device=self.device, dtype=self.dtype)   # last row: scratch
            self._slot = torch.full((1,), slots, device=self.device, dtype=torch.long)
            self._cache = _SlotStates(self._states, self._layout, self._slot)
            self._in = {n: torch.zeros(1, LATENT_DIM, n, device=self.device, dtype=self.dtype) for n in self.chunks}
            self._out: dict[int, torch.Tensor] = {}
            self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
            self._stream = torch.cuda.Stream(device=self.device, priority=-1 if high_priority else 0)
            self._capture()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-decode")

    async def decode_async(self, frames: torch.Tensor, handle: tuple[int, int]) -> torch.Tensor:
        return await asyncio.get_running_loop().run_in_executor(self._worker, self.decode, frames, handle)

    def shutdown(self):
        self._worker.shutdown(wait=False, cancel_futures=True)

    def _run(self, n: int) -> torch.Tensor:
        self._cache.begin()
        return self.vv.decode(self._in[n], cache=self._cache, sample_indices=self._index, use_cache=True)

    def _measure(self) -> tuple[dict[str, tuple[int, int, int]], int]:
        """Each convolution's state shape once a stream has run long enough for it to stop growing."""
        cache = _GrowingStates()
        x = torch.zeros(1, LATENT_DIM, max(self.chunks), device=self.device, dtype=self.dtype)
        shapes: dict[str, tuple[int, ...]] = {}
        for _ in range(64):
            out = self.vv.decode(x, cache=cache, sample_indices=self._index, use_cache=True)
            now = {layer: tuple(state.shape[1:]) for layer, state in cache.states.items()}
            if now == shapes:
                break
            shapes = now
        else:
            raise RuntimeError("the VibeVoice decoder's streaming states did not reach a fixed size")
        self.samples = out.shape[-1] // x.shape[-1]          # audio samples per latent
        layout, offset = {}, 0
        for layer, (channels, length) in shapes.items():
            if channels * length:
                layout[layer] = (offset, channels, length)
                offset += channels * length
        return layout, offset

    def _capture(self):
        pool = torch.cuda.graph_pool_handle()
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for n in self.chunks:
                for _ in range(3):                           # kernels and cuDNN choices settle outside the capture
                    self._run(n)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                    self._out[n] = self._run(n)
                self._graphs[n] = graph
            self._states.zero_()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------ streams
    def state_bytes(self) -> int:
        return self._states.numel() * self._states.element_size()

    def open(self, state: torch.Tensor | None = None) -> tuple[int, int]:
        """A stream's handle (slot, use count of the slot). state: a snapshot() to continue from, as if this
        stream had decoded the latents before it."""
        with self._lock:
            if not self._free:
                raise RuntimeError("all streaming decoder slots are in use")
            slot = self._free.pop()
            if state is not None:
                with torch.inference_mode(), torch.cuda.stream(self._stream):
                    self._states[slot].copy_(state)
            return slot, self._uses[slot]

    def snapshot(self, handle: tuple[int, int]) -> torch.Tensor:
        """The stream's decoder state after the latents it has decoded so far (a copy on the device)."""
        with self._lock, torch.inference_mode(), torch.cuda.stream(self._stream):
            return self._states[handle[0]].clone()

    def close(self, handle: tuple[int, int]):
        slot, use = handle
        with self._lock, torch.inference_mode(), torch.cuda.stream(self._stream):
            if self._uses[slot] != use:
                return
            self._uses[slot] += 1                            # a call of this stream still queued does nothing
            self._states[slot].zero_()                       # ready for the slot's next stream
            self._free.append(slot)

    def decode(self, frames: torch.Tensor, handle: tuple[int, int]) -> torch.Tensor:
        """The next latents of a stream: frames [T, 64] (VibeVoice's scale) -> audio [1, 1, T * samples] float32
        on the CPU. Blocking; decode_async runs it on the decoder's thread."""
        slot, use = handle
        out = torch.zeros(1, 1, frames.shape[0] * self.samples)
        if frames.shape[0] == 0:
            return out
        with self._lock, torch.inference_mode(), torch.cuda.stream(self._stream):
            if self._uses[slot] != use:
                return out                                   # the stream was closed meanwhile
            self._slot.fill_(slot)
            x = frames.to(self.device, self.dtype).t()[None]                 # [1, 64, T]
            done, parts = 0, []
            while done < frames.shape[0]:
                n = next(c for c in self.chunks if c <= frames.shape[0] - done)
                self._in[n].copy_(x[:, :, done:done + n])
                self._graphs[n].replay()
                parts.append(self._out[n].reshape(-1).to(torch.float32, copy=True))   # the next replay overwrites it
                done += n
            out[0, 0] = torch.cat(parts).cpu()               # waits for the replays
        return out
