"""VibeVoice's FFNs quantized layer by layer (also from host memory) and LayerStreamed, the encoder in host memory
(LITE_VIBEVOICE_ENCODER_OFFLOAD)."""
import gc
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tontaube.codec.offload import LayerStreamed
from tontaube.codec.vibevoice_quant import _QLinearModule, quantize_vibevoice
from tontaube.lite.quant import QLinear, QuantSpec

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (the int8 kernels)")


class FFN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, 4 * dim, bias=False)
        self.linear2 = nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x):
        return self.linear2(F.gelu(self.linear1(x)))


class Norm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(dim) + 0.5)

    def forward(self, x):                                  # [B, C, T], as VibeVoice's ConvRMSNorm
        return x * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + 1e-5).type_as(x) * self.weight[:, None]


class Block(nn.Module):
    """VibeVoice's Block1D as the encoder runs it: the parent calls the parts and reads the layer scale itself."""

    def __init__(self, dim):
        super().__init__()
        self.norm = Norm(dim)
        self.conv = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.ffn = FFN(dim)
        self.gamma = nn.Parameter(torch.rand(dim))


class Encoder(nn.Module):
    def __init__(self, dim=64, depth=3):
        super().__init__()
        self.stem = nn.Conv1d(1, dim, 4, stride=2)
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.register_buffer("scale", torch.tensor(0.5))

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            y = block.conv(block.norm(x))
            y = block.ffn(y.transpose(1, 2)).transpose(1, 2)
            x = x + y * block.gamma[:, None]               # read directly: the block itself is never called
        return x * self.scale


class Tokenizer(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        torch.manual_seed(0)
        self.encoder = Encoder().to(dtype)
        self.decoder = Encoder().to(dtype)


def _ffn_names(model):
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".ffn." in f".{n}."]


def test_quantize_vibevoice_releases_each_bf16_layer_and_keeps_host_layers_on_the_host():
    model = Tokenizer()
    names = _ffn_names(model)
    refs = [weakref.ref(model.get_submodule(n)) for n in names]
    weights = {n: model.get_submodule(n).weight.detach().clone() for n in names}
    spec = QuantSpec(8, 64)
    n, saved = quantize_vibevoice(model, spec, device="cpu", host=lambda name: name.startswith("encoder."))
    gc.collect()
    assert n == len(names) == 12 and saved > 0
    assert all(r() is None for r in refs)                              # no bf16 layer outlives its replacement
    for name in names:
        q = model.get_submodule(name)
        assert isinstance(q, _QLinearModule)
        want = QLinear.from_weight(weights[name], None, spec, "cpu", torch.float32)
        assert torch.equal(q.q.codes, want.codes) and torch.equal(q.q.scales, want.scales)
        assert torch.equal(q.q.mins, want.mins)


@GPU
def test_quantizing_from_host_memory_gives_the_codes_of_quantizing_on_the_gpu():
    """The load path: the model still in host memory, each layer quantized on the GPU; the codes are those of the
    earlier path (the whole bf16 model on the GPU, then quantized there)."""
    spec = QuantSpec(8, 128)
    on_gpu = Tokenizer(torch.bfloat16).cuda()
    want = {n: QLinear.from_weight(on_gpu.get_submodule(n).weight.data, None, spec, "cuda", torch.bfloat16)
            for n in _ffn_names(on_gpu)}
    from_host = Tokenizer(torch.bfloat16)
    quantize_vibevoice(from_host, spec, device="cuda", host=lambda name: name.startswith("encoder."))
    for name, w in want.items():
        q = from_host.get_submodule(name).q
        assert q.codes.device.type == ("cpu" if name.startswith("encoder.") else "cuda")
        assert torch.equal(q.codes.cpu(), w.codes.cpu()) and torch.equal(q.scales.cpu(), w.scales.cpu())
        assert torch.equal(q.mins.cpu(), w.mins.cpu())


def _streamed_against_resident(device, dtype, spec):
    torch.manual_seed(1)
    resident = Tokenizer(dtype)
    streamed = Tokenizer(dtype)
    streamed.load_state_dict(resident.state_dict())
    if spec is not None:
        quantize_vibevoice(resident, spec, device=device)
        quantize_vibevoice(streamed, spec, device=device, host=lambda name: name.startswith("encoder."))
    resident.to(device)
    streamed.encoder = LayerStreamed(streamed.encoder, device, resident=lambda m: isinstance(m, Block))
    streamed.to(device)
    x = torch.randn(2, 1, 64, device=device, dtype=dtype)
    with torch.inference_mode():
        want = resident.encoder(x)
        got = streamed.encoder(x)
        again = streamed.encoder(x)
    return resident, streamed, want, got, again


def test_layer_streamed_runs_the_same_layers_from_host_memory():
    _, streamed, want, got, again = _streamed_against_resident("cpu", torch.float32, None)
    assert torch.equal(got, want) and torch.equal(again, want)
    wrapper = streamed.encoder
    assert list(wrapper.parameters()) == []                            # the parent's parameters are the decoder's
    assert all(p.device.type == "cpu" for p in streamed.parameters())
    assert wrapper.units == 1 + 3 * 4                                 # stem; per block norm, conv, two FFN layers
    inner = wrapper.inner
    assert all("gamma" in n for n, _ in inner.named_parameters())      # only the directly read layer scales stay


@GPU
def test_layer_streamed_on_the_gpu_matches_the_resident_quantized_encoder():
    _, streamed, want, got, again = _streamed_against_resident("cuda", torch.bfloat16, QuantSpec(8, 64))
    assert torch.equal(got, want) and torch.equal(again, want)
    inner = streamed.encoder.inner
    assert next(streamed.parameters()).device.type == "cuda"         # .device follows the decoder
    assert inner.stem.weight.device.type == "cpu" and inner.stem.weight.is_pinned()
    assert inner.blocks[0].ffn.linear1.q.codes.device.type == "cpu"   # quantized layers wait on the host too
    assert inner.blocks[0].gamma.device.type == "cuda" and inner.scale.device.type == "cuda"


@GPU
def test_layer_streamed_puts_the_weights_back_after_a_failed_call():
    _, streamed, *_ = _streamed_against_resident("cuda", torch.bfloat16, QuantSpec(8, 64))
    with pytest.raises(RuntimeError):
        streamed.encoder(torch.randn(2, 3, 64, device="cuda", dtype=torch.bfloat16))   # wrong channel count
    inner = streamed.encoder.inner
    assert inner.stem.weight.device.type == "cpu"
    x = torch.randn(1, 1, 64, device="cuda", dtype=torch.bfloat16)
    assert streamed.encoder(x).shape[0] == 1                           # and the lock was released
