"""The streaming model's package on disk.

    adapter/config.json            the network's shape (`model`), the weight files, the models it expects
    adapter/*.safetensors          weights per component (float32) and the frozen DualCodec code tables
    adapter/latent_norm.json       x_norm = (x_raw - mean) / scale for VibeVoice latents
    sampler.json                   the flow head's sampler
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tontaube.direct.model import DirectConfig, Sampler


@dataclass(frozen=True)
class LatentNorm:
    mean: np.ndarray
    scale: float

    def normalise(self, raw) -> np.ndarray:
        return ((np.asarray(raw, np.float32) - self.mean) / self.scale).astype(np.float32)

    def denormalise(self, x) -> np.ndarray:
        return (np.asarray(x, np.float32) * self.scale + self.mean).astype(np.float32)


@dataclass
class Package:
    path: Path
    config: DirectConfig
    sampler: Sampler
    norm: LatentNorm
    meta: dict

    def tensors(self) -> dict[str, torch.Tensor]:
        """All weights and tables by their names, on the CPU."""
        from safetensors.torch import load_file

        out: dict[str, torch.Tensor] = {}
        for entry in self.meta["files"]:
            out.update(load_file(str(self.path / "adapter" / entry["path"])))
        return out


def read_package(path: str | Path) -> Package:
    path = Path(path).expanduser()
    config_file = path / "adapter" / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"{path} is not a streaming model package (no adapter/config.json)")
    meta = json.loads(config_file.read_text())
    flow = json.loads((path / "sampler.json").read_text())["flow_head"]
    if flow["solver"] not in ("sde", "euler"):
        raise ValueError(f"unsupported sampler {flow['solver']!r}")
    norm = json.loads((path / "adapter" / "latent_norm.json").read_text())
    return Package(
        path=path,
        config=DirectConfig.from_dict(meta["model"]),
        sampler=Sampler(steps=int(flow["steps"]), solver=flow["solver"], noise_scale=float(flow["noise_scale"]),
                        churn=float(flow["churn"]), renoise=float(flow["renoise"])),
        norm=LatentNorm(np.asarray(norm["mean"], np.float32), float(norm["scale"])),
        meta=meta,
    )
