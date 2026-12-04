"""VibeVoice on the GPU with weight-only quantized FFN layers (~88% of its weights)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from tontaube.lite.quant import QLinear, QuantSpec


class _QLinearModule(nn.Module):
    def __init__(self, q: QLinear):
        super().__init__()
        self.q = q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(x)


def qlinear_to(q: QLinear, device) -> QLinear:
    """q with its tensors on `device` (pinned when that is the host), in place."""
    for attr in ("weight", "codes", "scales", "mins", "bias", "dense_copy"):
        t = getattr(q, attr)
        if t is not None:
            t = t.to(device)
            if t.device.type == "cpu" and torch.cuda.is_available():
                t = t.pin_memory()
            setattr(q, attr, t)
    return q


def quantize_vibevoice(vv_tokenizer, spec: QuantSpec, device=None,
                       host: Callable[[str], bool] = lambda name: False) -> tuple[int, int]:
    """Replace VibeVoice FFN linears with weight-only quantized ones, one layer at a time.

    Each layer is quantized on `device` (default: where its weight is) and its bf16 weight is released before the
    next one, so the model never holds the quantized and the bf16 FFNs at once. With the model still in host memory
    and `device` the GPU, the bf16 FFNs never reach the GPU at all; the layers named by `host` are moved back to
    (pinned) host memory right after quantization (LITE_VIBEVOICE_ENCODER_OFFLOAD). The codes are those of the
    same layer quantized on `device` whatever the order of these steps.

    Returns (#layers replaced, bytes saved).
    """
    replaced, saved = 0, 0
    names = [name for name, mod in vv_tokenizer.named_modules()
             if isinstance(mod, nn.Linear) and ".ffn." in f".{name}."]
    for name in names:
        parent_name, attr = name.rsplit(".", 1)
        parent = vv_tokenizer.get_submodule(parent_name)
        lin = getattr(parent, attr)
        before = lin.weight.numel() * lin.weight.element_size()
        q = QLinear.from_weight(lin.weight.data, lin.bias.data if lin.bias is not None else None,
                                spec, lin.weight.device if device is None else torch.device(device), lin.weight.dtype)
        if host(name):
            qlinear_to(q, "cpu")
        setattr(parent, attr, _QLinearModule(q))
        del lin                                          # the bf16 layer goes with its last reference
        saved += before - (q.nbytes() - (q.bias.numel() * q.bias.element_size() if q.bias is not None else 0))
        replaced += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return replaced, saved
