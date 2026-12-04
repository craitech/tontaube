"""`voice_latents`: the VibeVoice latents of a voice reference, which TontaubeV1.1 Turbo reads next to `voice_tokens`.

A small object that describes itself, so a client stores it as it is and sends it back unchanged:
{"codec": "vibevoice_acoustic_v1", "dtype": "float16", "shape": [frames, 64], "data": "<base64>"}, `data` being the
latents as little-endian float16, row after row. /encode_voice returns it with the tokens (from the reference audio,
or from the tokens alone: decoded to audio and encoded again); /stream and /ws/stream read it with `voice_tokens`.
Latents of another encoder (another `codec`) are refused instead of read as these.
"""
import base64
import binascii
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from tontaube.config import DUALCODEC_HZ
from tontaube.voice_catalog import VoicePromptError

VOICE_LATENTS_CODEC = "vibevoice_acoustic_v1"
VOICE_LATENT_DIM = 64
VOICE_LATENT_HZ = 7.5                 # 3 latents per 5 DualCodec frames (12.5 Hz)
MAX_VOICE_LATENT_FRAMES = 450         # 60 seconds, the longest reference /encode_voice reads


class VoiceLatents(BaseModel):
    codec: str = Field(description=f"The encoder of the latents; this server reads {VOICE_LATENTS_CODEC!r}.")
    dtype: Literal["float16"] = Field(default="float16", description="Element type of `data`.")
    shape: list[int] = Field(description=f"[frames, {VOICE_LATENT_DIM}], {VOICE_LATENT_HZ:g} frames per second.")
    data: str = Field(description="Base64 of the latents, little-endian float16, row after row.")

    @model_validator(mode="after")
    def _check(self):
        if self.codec != VOICE_LATENTS_CODEC:
            raise ValueError(f"voice_latents of codec {self.codec!r}: this server reads {VOICE_LATENTS_CODEC!r} "
                             "(encode the voice again with /encode_voice)")
        if len(self.shape) != 2 or self.shape[1] != VOICE_LATENT_DIM:
            raise ValueError(f"voice_latents shape must be [frames, {VOICE_LATENT_DIM}], got {self.shape}")
        if not 1 <= self.shape[0] <= MAX_VOICE_LATENT_FRAMES:
            raise ValueError(f"voice_latents must have 1 to {MAX_VOICE_LATENT_FRAMES} frames, got {self.shape[0]}")
        try:
            raw = base64.b64decode(self.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("voice_latents data is not valid base64") from exc
        if len(raw) != self.shape[0] * VOICE_LATENT_DIM * 2:
            raise ValueError(f"voice_latents data holds {len(raw)} bytes, the shape needs "
                             f"{self.shape[0] * VOICE_LATENT_DIM * 2}")
        return self

    def array(self) -> np.ndarray:
        """The latents as float32 [frames, 64]."""
        raw = np.frombuffer(base64.b64decode(self.data), dtype="<f2")
        return raw.reshape(self.shape).astype(np.float32)


def pack_voice_latents(latents: np.ndarray) -> VoiceLatents:
    """float [frames, 64] -> VoiceLatents (float16)."""
    latents = np.asarray(latents, dtype=np.float32)
    if latents.ndim != 2 or latents.shape[1] != VOICE_LATENT_DIM:
        raise ValueError(f"latents must be [frames, {VOICE_LATENT_DIM}], got {latents.shape}")
    data = base64.b64encode(latents.astype("<f2").tobytes()).decode("ascii")
    return VoiceLatents(codec=VOICE_LATENTS_CODEC, shape=list(latents.shape), data=data)


def given_voice(voice_tokens: list[list[int]], latents: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """(codes int64 [P, 2], latents [3 P / 5, 64]) of a voice given as `voice_tokens` + `voice_latents`: the codes are
    the tokens' semantic row and first acoustic row, cut with the latents to whole 0.4 s units of their common start
    (at most `seconds`), as encode_voice cuts a reference."""
    if len(voice_tokens) < 2:
        raise VoicePromptError("voice_latents need voice_tokens with at least two rows (semantic + first acoustic)")
    frames = min(len(voice_tokens[0]), len(voice_tokens[1]), latents.shape[0] * 5 // 3,
                 int(seconds * DUALCODEC_HZ)) // 5 * 5
    if frames <= 0:
        raise VoicePromptError("the voice is shorter than 0.4 seconds")
    codes = np.array([voice_tokens[0][:frames], voice_tokens[1][:frames]], dtype=np.int64).T
    return codes, np.ascontiguousarray(latents[:frames * 3 // 5], dtype=np.float32)
