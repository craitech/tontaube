"""The 48 kHz upsampler of Turbo's streams (AP-BWE as in Flash, weights web/bwe.bin of the Flash release): optional, off by default.

The model's own rate is 24 kHz. With the upsampler loaded, a streaming request may ask for `sample_rate: 48000` (or the server's
default is set with STREAM_MODEL_SAMPLE_RATE=48000): the 24 kHz audio, after the lead trim, the end fade and the headroom, goes through
the upsampler piece by piece (streaming, about 50 ms look-ahead, nothing computed twice) and the stream carries 48 kHz audio. It keeps
the 24 kHz audio as it is below about 11.6 kHz and adds the band above. On the CPU the engine does it (libturbo_cpu); on the GPU the
stream does (flash/gpu/bwe.py).

STREAM_MODEL_UPSAMPLER=1 loads it (about 32 MB; on the GPU the matrices are decoded to fp32, about 130 MB); without it a request for 48000
is refused (422 `upsampler_unavailable`). GPU options: STREAM_MODEL_UPSAMPLER_GRAPH=1|0 (CUDA graph of the common piece, default 1; off when
the capture fails, with a warning) and STREAM_MODEL_UPSAMPLER_FP16=0|1 (matrix products in fp16, default 0: Pascal GPUs have no fast fp16).
STREAM_MODEL_SAMPLE_RATE=48000 implies STREAM_MODEL_UPSAMPLER=1 unless that is set to 0 (a conflict, refused at start).
"""
from __future__ import annotations

import os

NATIVE_RATE = 24000
UPSAMPLED_RATE = 48000
ENV = "STREAM_MODEL_UPSAMPLER"


def wanted() -> bool:
    """Whether this server loads the upsampler (STREAM_MODEL_UPSAMPLER, else on when the default rate is 48000)."""
    from tontaube.config import STREAM_MODEL_SAMPLE_RATE

    raw = (os.getenv(ENV) or "").strip().lower()
    if raw in ("", "auto"):
        return STREAM_MODEL_SAMPLE_RATE == UPSAMPLED_RATE
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        if STREAM_MODEL_SAMPLE_RATE == UPSAMPLED_RATE:
            raise ValueError(f"STREAM_MODEL_SAMPLE_RATE=48000 needs the upsampler, but {ENV}=0")
        return False
    raise ValueError(f"{ENV} must be 0 or 1, got {raw!r}")


def weights_path() -> str:
    """Local path of Flash's web/bwe.bin (FLASH_MODEL_PATH: a local copy of the Flash release, else Hugging Face at the pinned revision)."""
    from flash.common.stream import release

    _, get = release(os.environ.get("FLASH_MODEL_PATH") or None)
    return str(get("web/bwe.bin"))


def _flag(name: str, default: bool) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


def load_gpu(device: str = "cuda"):
    """The GPU upsampler (flash.gpu.bwe.BWE): CUDA graph of the common piece unless STREAM_MODEL_UPSAMPLER_GRAPH=0 (or the capture fails: then
    without, with a warning), fp32 unless STREAM_MODEL_UPSAMPLER_FP16=1."""
    import torch
    from flash.gpu.bwe import BWE
    from tontaube.logging_utils import get_logger

    path, half = weights_path(), _flag("STREAM_MODEL_UPSAMPLER_FP16", False)
    if _flag("STREAM_MODEL_UPSAMPLER_GRAPH", True):
        try:
            with torch.inference_mode():  # the capture updates the CUDA generator state, which the model's own graphs made an inference tensor
                return BWE(path, device=device, graph=True, half=half)
        except Exception as exc:  # noqa: BLE001  (a card the capture does not work on)
            get_logger("upsample").warning("upsampler: CUDA graph capture failed (%s); running without graph", exc)
    return BWE(path, device=device, graph=False, half=half)


_PRIORITY = {}


def _priority_stream():
    """The upsampler's pieces run on a high-priority CUDA stream: on the default stream they queue behind the model's work for the next text
    segment (the first piece of a request waited ~650 ms for it on the GTX 1070 Ti)."""
    import torch

    dev = torch.cuda.current_device()
    if dev not in _PRIORITY:
        _PRIORITY[dev] = torch.cuda.Stream(device=dev, priority=-1)
    return torch.cuda.stream(_PRIORITY[dev])


class StreamUpsampler:
    """One request's 24 kHz -> 48 kHz on the GPU: chunks [1, 1, T] (float32, CPU) in, chunks at 48 kHz out, each a whole number of 20 ms frames
    except the last (flash.gpu.bwe.Stream: the output of the pieces equals the upsampler over the whole stream; it lags the input by its look-ahead,
    about 52 ms). push() returns None while a chunk is still inside the look-ahead; finish() returns the rest."""
    FRAME = 960

    def __init__(self, bwe):
        from flash.gpu.bwe import Stream

        self._stream, self._in, self._carry = Stream(bwe), 0, None

    def _frames(self, out, final: bool):
        import torch

        if out is not None:
            piece = torch.from_numpy(out)
            self._carry = piece if self._carry is None else torch.cat([self._carry, piece])
        if self._carry is None:
            return None
        n = len(self._carry) if final else len(self._carry) // self.FRAME * self.FRAME
        if not n:
            return None
        chunk, self._carry = self._carry[:n], (self._carry[n:] if n < len(self._carry) else None)
        return chunk[None, None]

    def push(self, chunk):
        audio = chunk.reshape(-1).numpy()
        with _priority_stream():
            out = self._stream.push(self._in, audio)
        self._in += len(audio)
        return self._frames(None if out is None else out[1], False)

    def finish(self):
        with _priority_stream():
            out = self._stream.finish()
        return self._frames(None if out is None else out[1], True)


def available(engine=None) -> bool:
    """Whether `engine` can stream at 48 kHz (it has the upsampler loaded)."""
    return bool(getattr(engine, "upsampler", None))


def unavailable_message() -> str:
    return (f"sample_rate {UPSAMPLED_RATE} needs the upsampler, which this server did not load (start it with {ENV}=1); "
            f"use {NATIVE_RATE} (the default)")
