"""Frame grids and noise of the streaming model.

Code frames run at 12.5 Hz (DualCodec, 1920 samples at 24 kHz), latent frames at 7.5 Hz (VibeVoice, 3200 samples):
3 latent frames per 5 code frames. Latent t is read at the code frame that ends it, and fed back one frame later.
The noise of latent t is a pure function of (seed, t): its start noise from a counter hash, the sampler's fresh
noise from a generator seeded by the start noise. It does not depend on chunking or on other streams.
"""
from __future__ import annotations

import numpy as np
import torch

CODE_SAMPLES = 1920
LATENT_SAMPLES = 3200
LATENT_DIM = 64
_M = 0xFFFFFFFF


def readout_pos(t: int) -> int:
    """Code frame whose state produces latent frame t: ceil(5 (t + 1) / 3)."""
    return (5 * (t + 1) + 2) // 3


def n_code_positions(n_lat: int) -> int:
    """Code frames needed to produce n_lat latent frames."""
    return readout_pos(n_lat - 1) + 1 if n_lat > 0 else 0


def readout_latent(s: int) -> int | None:
    """Latent frame read at code frame s, or None."""
    t = (3 * s) // 5 - 1
    for c in (t, t + 1):
        if c >= 0 and readout_pos(c) == s:
            return c
    return None


def n_latents(n_codes: int) -> int:
    """Whole latent frames covered by n_codes code frames."""
    return n_codes * CODE_SAMPLES // LATENT_SAMPLES


def _pcg(x: np.ndarray) -> np.ndarray:
    x = (x * 747796405 + 2891336453) & _M
    w = (((x >> ((x >> 28) + 4)) ^ x) * 277803737) & _M
    return ((w >> 22) ^ w) & _M


def frame_noise(seed: int, t_abs: np.ndarray, dim: int = LATENT_DIM) -> np.ndarray:
    """Standard normal start noise [len(t_abs), dim] float32 of the latent frames t_abs."""
    seed = np.asarray([[int(seed)]], dtype=np.int64)
    t = np.asarray(t_abs, dtype=np.int64).reshape(-1, 1)
    d = np.arange(dim, dtype=np.int64)[None]
    base = _pcg(_pcg(_pcg(seed & _M) ^ ((seed >> 32) & _M)) ^ _pcg(t & _M))
    u1 = (_pcg(base ^ _pcg(2 * d + 1)).astype(np.float64) + 0.5) / 4294967296.0
    u2 = (_pcg(base ^ _pcg(2 * d + 2 + 1000003)).astype(np.float64) + 0.5) / 4294967296.0
    return (np.sqrt(-2.0 * np.log(u1)) * np.cos(2 * np.pi * u2)).astype(np.float32)


class NoiseSource:
    """The noise of one stream: block(t) = [steps, dim] float32, row 0 the start noise of latent t, rows 1.. the
    fresh noise of sampler steps 0 .. steps - 2 (zeros where the sampler uses none)."""

    def __init__(self, seed: int, steps: int, fresh: bool, t_abs0: int = 0, ahead: int = 16):
        self.seed, self.steps, self.fresh, self.t_abs0, self.ahead = int(seed), steps, fresh, t_abs0, ahead
        self._first = 0
        self._blocks = torch.zeros(0, steps, LATENT_DIM)

    def _make(self, t0: int, n: int) -> torch.Tensor:
        start = torch.from_numpy(frame_noise(self.seed, self.t_abs0 + np.arange(t0, t0 + n)))
        out = torch.zeros(n, self.steps, LATENT_DIM)
        out[:, 0] = start
        if self.fresh and self.steps > 1:
            for i in range(n):
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(start[i].abs().sum().item() * 1e4) % (2 ** 31 - 1))
                out[i, 1:] = torch.randn(self.steps - 1, LATENT_DIM, generator=gen)
        return out

    def block(self, t: int) -> torch.Tensor:
        if not self._first <= t < self._first + self._blocks.shape[0]:
            self._first, self._blocks = t, self._make(t, self.ahead)
        return self._blocks[t - self._first]
