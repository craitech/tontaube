"""The Turbo CPU engine's tensor file (TTLM, see turbo/engine/tt_engine.cpp `File`): writer with the engine's linear
layouts, reader.

The linear layers are converted with tontaube.lite.cpu.linear.CpuLinear (q4: uint8 codes [N, K/64, 32]; q8: int8
codes [N, K/128, 128]; fp16 scales / mins per group; else dense fp32 `<name>.w` [N, K]).

File layout: magic "TTLM0001", u32 tensor count, u32 0; per tensor a 104-byte entry (name[48], u32 dtype, u32 ndim,
4 x u64 dims, u64 offset, u64 nbytes); the data follows, every tensor start aligned to 64 bytes, zero padding.
"""
import os
import struct

import numpy as np
import torch

DT = {np.dtype("uint8"): 0, np.dtype("int8"): 1, np.dtype("float16"): 2, np.dtype("float32"): 3, np.dtype("int32"): 4}
RD = {v: k for k, v in DT.items()}


def lite():
    """The server's lite modules (CpuLinear, QLinear, QuantSpec, load_linears, save_linears)."""
    from tontaube.lite.cpu.linear import CpuLinear
    from tontaube.lite.quant import QLinear, QuantSpec
    from tontaube.lite.weights import load_linears, save_linears
    return CpuLinear, QLinear, QuantSpec, load_linears, save_linears


class Writer:
    def __init__(self):
        self.entries = []
        self.kinds = {}

    def add(self, name, t):
        a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
        assert len(name) < 48 and a.dtype in DT, (name, a.dtype)
        self.entries.append((name, np.ascontiguousarray(a)))

    def dense(self, name, w, b):
        """A dense fp32 linear layer [N, K] (+ bias [N])."""
        self.add(name + ".w", w.float())
        if b is not None:
            self.add(name + ".bias", b.float())
        self.kinds[name] = "f32"

    def cpu_linear(self, name, q):
        """A QLinear (the server's lite format) in the engine's layout, converted by CpuLinear (same codes)."""
        CpuLinear = lite()[0]
        L = CpuLinear(q)
        if L.kind == "f32":
            self.add(name + ".w", L.weight.float())
        else:
            self.add(name + ".codes", L.codes)
            self.add(name + ".scales", L.scales)
            self.add(name + ".mins", L.mins)
        if L.bias is not None:
            self.add(name + ".bias", L.bias.float())
        self.kinds[name] = L.kind
        return L.kind

    def save(self, path):
        e = self.entries
        off = (16 + len(e) * 104 + 63) // 64 * 64
        with open(path, "wb") as f:
            f.write(b"TTLM0001" + struct.pack("<II", len(e), 0))
            for name, a in e:
                dims = list(a.shape) + [0] * (4 - a.ndim)
                f.write(name.encode().ljust(48, b"\0") + struct.pack("<II4QQQ", DT[a.dtype], a.ndim, *dims, off, a.nbytes))
                off = (off + a.nbytes + 63) // 64 * 64
            for name, a in e:
                f.write(b"\0" * (-f.tell() % 64))
                f.write(a.tobytes())
        print(f"{path}: {len(e)} tensors, {os.path.getsize(path) / 2**20:.1f} MiB", flush=True)


def read(path) -> dict:
    """name -> numpy array (memory-mapped, read only)."""
    b = np.memmap(path, dtype=np.uint8, mode="r")
    assert bytes(b[:8]) == b"TTLM0001", path
    out = {}
    n = struct.unpack_from("<I", b, 8)[0]
    for i in range(n):
        e = 16 + i * 104
        name = bytes(b[e:e + 48]).split(b"\0")[0].decode()
        dt, nd = struct.unpack_from("<II", b, e + 48)
        dims = struct.unpack_from("<4Q", b, e + 56)[:nd]
        off, nb = struct.unpack_from("<QQ", b, e + 88)
        out[name] = np.frombuffer(b, dtype=RD[dt], count=nb // RD[dt].itemsize, offset=off).reshape(dims)
    return out
