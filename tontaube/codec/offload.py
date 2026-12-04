"""Module weights kept in pinned host memory and moved to the device only while used."""
from __future__ import annotations

import threading
from typing import Callable

import torch
import torch.nn as nn


class HostResident:
    """Keeps a module's parameters in pinned host memory between uses."""

    def __init__(self, module: nn.Module, device: torch.device):
        self.module = module
        self.device = device
        self.host = {}
        for name, p in module.named_parameters():
            self.host[name] = p.data.detach().to("cpu").pin_memory()
            p.data = self.host[name]
        for name, b in module.named_buffers():
            # Buffers are small; keep them on the device.
            b.data = b.data.to(device)

    def __enter__(self):
        for name, p in self.module.named_parameters():
            p.data = self.host[name].to(self.device, non_blocking=True)
        return self.module

    def __exit__(self, *exc):
        for name, p in self.module.named_parameters():
            p.data = self.host[name]
        return False


_QLINEAR_TENSORS = ("weight", "codes", "scales", "mins", "bias", "dense_copy")


def _pinned(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().to("cpu")
    return t.pin_memory() if torch.cuda.is_available() else t


class LayerStreamed(nn.Module):
    """`module` with its weights in pinned host memory: every submodule that holds weights of its own is copied to
    `device` right before its forward and dropped right after it, so a call holds one layer's weights at a time
    (offload_semantic_model streams W2V-BERT's layers the same way). The same tensors, so the same results.

    A quantized layer (an attribute `q` holding tontaube.lite.quant.QLinear) is streamed with its codes, scales and
    offsets. Buffers stay on the device, and so do the own weights of submodules for which `resident(m)` is true:
    weights a parent reads directly instead of calling the submodule that holds them. The wrapped module is not a
    registered submodule, so the weights are not among the parent's parameters (nor does the parent's `.device`
    follow them). One call at a time."""

    def __init__(self, module: nn.Module, device, resident: Callable[[nn.Module], bool] = lambda m: False):
        super().__init__()
        object.__setattr__(self, "inner", module)
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self.host_bytes = 0
        self.units = 0
        for m in module.modules():
            for name, b in m.named_buffers(recurse=False):
                setattr(m, name, b.to(self.device))
            if resident(m):
                for name, p in m.named_parameters(recurse=False):
                    p.data = p.data.to(self.device)
                continue
            slots: list[tuple[object, str, torch.Tensor]] = []
            for name, p in list(m.named_parameters(recurse=False)):
                del m._parameters[name]                    # a plain tensor attribute from now on
                host = _pinned(p)
                setattr(m, name, host)
                slots.append((m, name, host))
            q = getattr(m, "q", None)
            if q is not None and all(hasattr(q, a) for a in _QLINEAR_TENSORS):
                for attr in _QLINEAR_TENSORS:
                    t = getattr(q, attr)
                    if t is not None:
                        host = _pinned(t)
                        setattr(q, attr, host)
                        slots.append((q, attr, host))
            if not slots:
                continue
            self.units += 1
            self.host_bytes += sum(t.numel() * t.element_size() for _, _, t in slots)
            m.register_forward_pre_hook(self._loader(slots))
            m.register_forward_hook(self._unloader(slots), always_call=True)

    def _loader(self, slots):
        device = self.device

        def load(_module, _args):
            for holder, attr, host in slots:
                setattr(holder, attr, host.to(device, non_blocking=True))
        return load

    @staticmethod
    def _unloader(slots):
        def unload(_module, _args, _output):
            for holder, attr, host in slots:
                setattr(holder, attr, host)
        return unload

    def train(self, mode: bool = True):
        self.inner.train(mode)
        return super().train(mode)

    def forward(self, *args, **kwargs):
        with self._lock:
            return self.inner(*args, **kwargs)
