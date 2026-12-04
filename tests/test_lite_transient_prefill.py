"""LITE_DENSE_PREFILL=transient: many-row calls of the quantized layers unpack into one scratch matrix per model and
run cuBLAS there (tontaube.lite.quant.TransientDense)."""
import pytest
import torch

from tests.test_lite_engine import DC, _prompt, tiny_dir  # noqa: F401  (tiny_dir is a fixture)


def test_switch_parsing(monkeypatch):
    from tontaube.lite.quant import dense_prefill_codebooks, transient_dtype, transient_prefill_codebooks

    for value, copy, transient in (
        (None, set(), set()), ("off", set(), set()), ("transient", set(), {0, 1, 2, 3}),
        ("cb0,transient", {0}, {1, 2, 3}), ("transient, cb2", {2}, {0, 1, 3}), ("all,transient", {0, 1, 2, 3}, set()),
        ("cb0", {0}, set()), ("all", {0, 1, 2, 3}, set()),
    ):
        env = {} if value is None else {"LITE_DENSE_PREFILL": value}
        assert dense_prefill_codebooks(4, env) == copy, value
        assert transient_prefill_codebooks(4, env) == transient, value
    for bad in ("transient,cb9", "transient2", "cb0;transient"):
        with pytest.raises(ValueError):
            dense_prefill_codebooks(4, {"LITE_DENSE_PREFILL": bad})

    cpu = torch.device("cpu")
    from tontaube.lite.quant import transient_transposed

    assert not transient_transposed({}) and not transient_transposed({"LITE_DENSE_PREFILL_TRANSPOSE": "0"})
    assert transient_transposed({"LITE_DENSE_PREFILL_TRANSPOSE": "1"})
    with pytest.raises(ValueError):
        transient_transposed({"LITE_DENSE_PREFILL_TRANSPOSE": "yes"})
    assert transient_dtype(cpu, {}) == torch.float32
    assert transient_dtype(cpu, {"LITE_DENSE_PREFILL_DTYPE": "bf16"}) == torch.bfloat16
    assert transient_dtype(cpu, {"LITE_DENSE_PREFILL_DTYPE": "FP32"}) == torch.float32
    for bad in ("fp16", "half", "int8"):
        with pytest.raises(ValueError):
            transient_dtype(cpu, {"LITE_DENSE_PREFILL_DTYPE": bad})
    import tontaube.lite.quant as quant

    for capability, want in (((6, 1), torch.float32), ((6, 9), torch.float32), ((7, 0), torch.bfloat16), ((7, 5), torch.bfloat16),
                             ((8, 0), torch.bfloat16),
                             ((8, 6), torch.bfloat16), ((9, 0), torch.bfloat16)):
        monkeypatch.setattr(quant.torch.cuda, "get_device_capability", lambda device=None, c=capability: c)
        assert transient_dtype(torch.device("cuda", 0), {}) == want, capability
        assert transient_dtype(torch.device("cuda", 0), {"LITE_DENSE_PREFILL_DTYPE": "auto"}) == want


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_unpack_gives_the_values_of_dequantize():
    """The scratch is written by a faster kernel than the per-call dequantization; the values are the same bits,
    in fp32 and bf16, for int4 and int8, partial tiles, and shapes it hands back to dequantize()."""
    from tontaube.lite.gpu.kernels import dequantize, unpack_into, unpack_supported
    from tontaube.lite.quant import QLinear, QuantSpec

    torch.manual_seed(0)
    dev = torch.device("cuda")
    cases = [(4, 64, 384, 2048), (4, 64, 200, 6144), (8, 128, 130, 640), (4, 32, 100, 96), (8, 64, 70, 192),
             (4, 2048, 33, 2048), (4, 8, 40, 64)]
    for bits, group, n, k in cases:
        q = QLinear.from_weight(torch.randn(n, k, device=dev), None, QuantSpec(bits, group), dev)
        assert unpack_supported(bits, q.spec.group, k) == (group >= 16)
        for dtype in (torch.float32, torch.bfloat16):
            want = dequantize(q.codes, q.scales, q.mins, bits, q.spec.group, n, k, dtype=dtype)
            got = unpack_into(q.codes, q.scales, q.mins, bits, q.spec.group,
                              torch.full((n, k), float("nan"), device=dev, dtype=dtype))
            assert torch.equal(want, got), (bits, group, n, k, dtype)
            got_t = unpack_into(q.codes, q.scales, q.mins, bits, q.spec.group,
                                torch.full((k, n), float("nan"), device=dev, dtype=dtype), transposed=True)
            assert torch.equal(want.t(), got_t), (bits, group, n, k, dtype, "transposed")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fp32_scratch_is_closer_to_the_quantized_kernel():
    """fp32 scratch: the weights are not rounded to bf16, as in the GEMV, so many-row products stay closer to the
    GEMV's than the default dequantize-to-bf16 path does; bf16 scratch gives the default path's values."""
    from tontaube.lite.gpu.kernels import qgemv
    from tontaube.lite.quant import QLinear, QuantSpec, TransientDense

    torch.manual_seed(1)
    dev = torch.device("cuda")
    q = QLinear.from_weight(torch.randn(512, 1024, device=dev) * 0.05, None, QuantSpec(4, 64), dev)
    x = torch.randn(160, 1024, device=dev, dtype=torch.bfloat16)
    gemv = torch.cat([qgemv(x[i:i + 64].contiguous(), q.codes, q.scales, q.mins, 4, 64, q.n_out)
                      for i in range(0, 160, 64)]).float()
    default = q(x).float()
    fp32 = TransientDense([q], torch.float32, dev).linear(q, x)
    bf16 = TransientDense([q], torch.bfloat16, dev).linear(q, x)
    assert fp32.dtype == bf16.dtype == torch.bfloat16 and torch.equal(bf16, q(x))
    fp32 = fp32.float()
    assert (fp32 - gemv).abs().max() <= (default - gemv).abs().max()
    assert (fp32 - gemv).abs().mean() < 0.5 * (default - gemv).abs().mean()
    assert (fp32 == gemv).float().mean() > (default == gemv).float().mean()
    # LITE_DENSE_PREFILL_TRANSPOSE: the scratch holds W^T; the same product up to fp32 summation order
    fp32_t = TransientDense([q], torch.float32, dev, transposed=True).linear(q, x).float()
    assert (fp32_t - fp32).abs().max() <= (default - gemv).abs().max()
    assert (fp32_t - gemv).abs().mean() < 0.5 * (default - gemv).abs().mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype,transpose", [("bf16", "0"), ("fp32", "0"), ("fp32", "1")])
def test_transient_prefill_in_the_engine(tiny_dir, monkeypatch, dtype, transpose):  # noqa: F811
    """The decoder layers of each model share one scratch of their largest matrix (the head keeps its own path).
    bf16 with the GEMV range left alone (crossover 65): the same bits as without the switch in the plain prefill,
    the prompt graphs and the decode step. Measured crossover, and fp32: within bf16 rounding of the prompt states,
    the tolerance the resident copy (LITE_DENSE_PREFILL=cb0) was accepted with."""
    from types import SimpleNamespace

    import tontaube.lite.quant as quant
    from tontaube.lite.gpu.engine import build_gpu_engines
    from tontaube.lite.gpu.prompt import PromptGraphs
    from tontaube.lite.plans import parse_plan
    from tontaube.lite.quant import GEMV_MAX_ROWS

    config = SimpleNamespace(max_model_len_per_cb=[512], max_num_seqs_per_cb=[1], lite_kv_tokens_per_cb=[2048])
    prompts = [_prompt(1, 100) + [DC + 5], _prompt(1, 60) + [DC + 7], _prompt(1, 20)]   # > and <= 64 rows

    def run(m):
        blocks = list(range(m.blocks_per_seq))
        graphs = PromptGraphs(m, max_prefix=32, buckets=(64, 128))
        got = []
        for ids in prompts:
            logits, hidden = m.prefill(ids, blocks, return_hidden=True)
            got += [logits.clone(), hidden.clone()]
            for _ in range(2):                                   # the voice block is stored, then the graph runs
                logits, hidden = graphs.prefill(ids, blocks, 20)
            got += [logits.clone(), hidden.clone()]
            got.append(m.decode(torch.tensor([DC + 9], device="cuda"), torch.tensor([len(ids)], device="cuda"),
                                torch.tensor([blocks], device="cuda", dtype=torch.int32),
                                torch.tensor([len(ids) + 1], device="cuda", dtype=torch.int32),
                                torch.tensor([len(ids)], device="cuda")).clone())
        return got

    measure = quant.transient_crossover
    monkeypatch.setenv("LITE_DENSE_PREFILL_DTYPE", dtype)
    monkeypatch.setenv("LITE_DENSE_PREFILL_TRANSPOSE", transpose)
    results = {}
    for name, setting in (("off", None), ("measured", "transient"), ("above64", "transient")):
        if setting is None:
            monkeypatch.delenv("LITE_DENSE_PREFILL", raising=False)
        else:
            monkeypatch.setenv("LITE_DENSE_PREFILL", setting)
        if name == "above64":
            monkeypatch.setattr(quant, "transient_crossover", lambda q, dtype=None: GEMV_MAX_ROWS + 1)
        (engine,) = build_gpu_engines(config, [str(tiny_dir)], [parse_plan("int4g32")], bundle=None)
        try:
            m = engine.model
            lin = m.linears()
            layers = [q for key, q in lin.items() if key.startswith("layers.")]
            if setting is None:
                assert m.transient is None and all(q.transient is None for q in lin.values())
            else:
                scratch = m.transient
                assert scratch is not None and scratch.dtype == quant._SCRATCH_DTYPES[dtype]
                assert scratch.transposed == (transpose == "1")
                assert all(q.transient is scratch for q in layers)
                assert lin["head.fc1"].transient is None and lin["head.fc2"].transient is None
                assert scratch.buf.numel() == max(q.n_out * q.k_in for q in layers)
                assert all(q.dense_copy is None for q in lin.values())
            results[name] = run(m)
        finally:
            engine.shutdown()
    assert measure is not quant.transient_crossover
    pairs = list(zip(results["off"], results["above64"]))
    if dtype == "bf16":
        assert all(torch.equal(a, b) for a, b in pairs)
    for other in ("measured", "above64"):
        for a, b in zip(results["off"], results[other]):
            assert torch.isfinite(b.float()).all()
            assert float((a.float() - b.float()).abs().max()) <= 0.05 * float(a.float().abs().max()) + 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_model_with_the_copy_gets_no_scratch(tiny_dir, monkeypatch):  # noqa: F811
    """cb0,transient: CB0 keeps its resident copy and no scratch (the transient path is for the models without a
    copy; which those are is test_switch_parsing's)."""
    from types import SimpleNamespace

    from tontaube.lite.gpu.engine import build_gpu_engines
    from tontaube.lite.plans import parse_plan

    monkeypatch.setenv("LITE_DENSE_PREFILL", "cb0,transient")
    config = SimpleNamespace(max_model_len_per_cb=[256], max_num_seqs_per_cb=[1], lite_kv_tokens_per_cb=[1024])
    (engine,) = build_gpu_engines(config, [str(tiny_dir)], [parse_plan("int4g32")], bundle=None)
    try:
        m = engine.model
        assert m.transient is None
        assert all(q.dense_copy is not None and q.transient is None for q in m.linears().values())
    finally:
        engine.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_default_path_unpacks_the_same_bits_as_before():
    """QLinear.dense(), the per-call matrix of the default many-row path (no copy, no scratch) and the source of the
    resident copy, is written by the faster unpack kernel: the same bits as kernels.dequantize(), and so the same
    output of a 151-row call as dequantize + F.linear, the code before."""
    import torch.nn.functional as F

    from tontaube.lite.gpu.kernels import dequantize
    from tontaube.lite.quant import QLinear, QuantSpec

    torch.manual_seed(1)
    dev = torch.device("cuda")
    for bits, group, n, k, bias in [(4, 64, 6144, 2048, False), (4, 64, 2048, 2048, True), (8, 128, 640, 1024, True),
                                    (4, 32, 100, 96, False), (4, 8, 40, 64, False), (4, 2048, 33, 2048, False)]:
        b = torch.randn(n, device=dev, dtype=torch.bfloat16) if bias else None
        q = QLinear.from_weight(torch.randn(n, k, device=dev), b, QuantSpec(bits, group), dev)
        for dtype in (torch.bfloat16, torch.float32):
            want = dequantize(q.codes, q.scales, q.mins, bits, q.spec.group, n, k, dtype=dtype)
            assert torch.equal(q.dense(dtype), want), (bits, group, n, k, dtype)
        x = torch.randn(151, k, device=dev, dtype=torch.bfloat16)
        before = F.linear(x, dequantize(q.codes, q.scales, q.mins, bits, q.spec.group, n, k), q.bias)
        assert torch.equal(q(x), before), (bits, group, n, k)


def test_unpack_kernel_switch_parsing():
    pytest.importorskip("triton")
    from tontaube.lite.gpu.kernels import unpack_kernel_enabled

    assert unpack_kernel_enabled({}) and unpack_kernel_enabled({"LITE_UNPACK_KERNEL": "1"})
    for off in ("0", "off", "OFF", "false", " no "):
        assert not unpack_kernel_enabled({"LITE_UNPACK_KERNEL": off}), off


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_unpack_kernel_kill_switch(monkeypatch):
    """LITE_UNPACK_KERNEL=0: dense() and unpack_into() go through dequantize() (the pre-unpack_into path) and give the
    same bits; by default dense() runs _unpack_kernel and never calls dequantize()."""
    import tontaube.lite.gpu.kernels as kernels
    from tontaube.lite.quant import QLinear, QuantSpec

    torch.manual_seed(2)
    dev = torch.device("cuda")
    q = QLinear.from_weight(torch.randn(130, 640, device=dev), None, QuantSpec(4, 64), dev)
    calls = []
    real = kernels.dequantize
    monkeypatch.setattr(kernels, "dequantize", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    monkeypatch.delenv("LITE_UNPACK_KERNEL", raising=False)
    default = q.dense()
    assert not calls
    monkeypatch.setenv("LITE_UNPACK_KERNEL", "0")
    assert torch.equal(q.dense(), default) and len(calls) == 1
    out = torch.empty((130, 640), device=dev, dtype=torch.float32)
    assert torch.equal(kernels.unpack_into(q.codes, q.scales, q.mins, 4, 64, out), real(
        q.codes, q.scales, q.mins, 4, 64, 130, 640, dtype=torch.float32)) and len(calls) == 2
