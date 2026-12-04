"""GPU tests of the streaming model's runtime (tontaube/direct) on a tiny random model.

The plain-PyTorch reference (tests/direct_reference.py) is fed the runtime's own picks and latents:
at every frame its own argmax must be the runtime's pick (or lose to it by a rounding-size margin) and its own
flow-head sample, from its own condition and the same noise, must equal the runtime's latent. In fp32 this pins the
logic (prefix, ring window, feed and readout frames, code sums, condition, sampler); in bf16 it bounds the numerics.
The window is 8 frames, so the rings wrap many times. The engine test runs streams side by side, in shared batches,
against the same streams alone. The graph decoder (tontaube/direct/vv_decode.py) is run on a small causal decoder with
the VibeVoice decoder's cache protocol, against that decoder's own streaming calls.
"""
import asyncio
import math
import threading

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = "cuda"
N_CODES, N_CB0, SIDE = 64, 128, 96
CFG = dict(
    n_layers=2, d=64, n_heads=4, n_kv=2, head_dim=64, ffn=128, rope_theta=1e6, eps=1e-6, audio_head_hidden=128,
    window=8, lag=1, a_sees_b=False, head_cb1=True, prompt_cb1=True, prompt_cb0=True, head_width=64, head_blocks=2,
    head_ffn=128, side_dim=SIDE, head_cond_dim=128, res_levels=0, n_text_rows=8, cb2_stage=True, cb2_layers=[0, 1],
    cb3_level=True, cb3_layers=[0], head_prev_codes=2, one_token=True, prompt_onetok=False, cb45_levels=2,
    cb67_levels=2, cb67_ffn=64, cb67_head_hidden=32, cb45_head_hidden=32, cb45_ffn=64, cond_depth=2, pad_row=5,
    n_codes=N_CODES, n_cb0=N_CB0,
)
STEPS = 6


@pytest.fixture(scope="module")
def tiny():
    """(reference model on the GPU in fp32, its tensors by name)."""
    from tests import direct_reference as R

    torch.manual_seed(0)
    ref = R.VVAdapter(CFG)
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if name.endswith("norm.weight") or "_norm.weight" in name or "layernorm.weight" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif name == "absent":
                p.copy_(0.1 * torch.randn_like(p))
        for name, b in ref.named_buffers():
            b.copy_(torch.randn_like(b) * (1.0 if b.shape[-1] == 8 else 0.05))
    ref = ref.to(DEV).eval()
    tensors = {k: v.detach().cpu() for k, v in ref.state_dict().items()}
    tensors.update({k: v.detach().cpu() for k, v in ref.named_buffers()})
    return ref, tensors


def _model(tensors, dtype, graphs, max_streams=2, max_batch=1, steps=STEPS):
    from tontaube.direct.model import DirectConfig, DirectModel, Sampler

    with torch.inference_mode():
        m = DirectModel(tensors, DirectConfig.from_dict(CFG), Sampler(steps=steps), max_streams=max_streams,
                        max_batch=max_batch, max_prompt_frames=10, dtype=dtype)
        if graphs:
            m.capture_graphs(list(range(1, max_batch + 1)))
    return m


def _request(seed, n_lat=14, prompt_frames=10):
    from tontaube.direct import framing

    g = torch.Generator().manual_seed(seed)
    frames = framing.n_code_positions(n_lat)
    return {
        "seed": 1000 + seed, "n_lat": n_lat, "frames": frames, "n_codes": frames - 1,   # the last frame is absent
        "codes": torch.randint(0, N_CB0, (frames,), generator=g),
        "side": torch.randn(frames, SIDE, generator=g),
        "prompt_codes": torch.stack([torch.randint(0, N_CB0, (prompt_frames,), generator=g),
                                     torch.randint(0, N_CODES, (prompt_frames,), generator=g)], 1),
        "prompt_lat": torch.randn(prompt_frames * 3 // 5, 64, generator=g),
    }


def _run(m, req, slot=0):
    """Free run on the runtime: (latents [n_lat, 64], picks [7, frames - 1])."""
    from tontaube.direct import framing

    prefix = m.build_prefix(req["prompt_codes"], req["prompt_lat"])
    m.open_slot(slot, prefix)
    noise = framing.NoiseSource(req["seed"], m.sampler.steps, True)
    side = req["side"].to(DEV, m.dtype)
    lat, picks = [], []
    for s in range(req["frames"]):
        present = s < req["n_codes"]
        t = m.control(0, slot, s, req["prompt_codes"].shape[0], int(req["codes"][s]) if present else None)
        m.step(1, s >= 1, t is not None, [side[s] if present else None], [noise.block(t)] if t is not None else None)
        if s >= 1:
            picks.append(m._picks[0].clone())
        if t is not None:
            lat.append(m._lat[0].clone())
    return torch.stack(lat), torch.stack(picks, 1)


def _forced_reference(ref, req, lat, picks, bf16):
    """The reference fed the runtime's picks and latents: (logit margins of its disagreeing picks, relative RMS
    errors of its own samples against the latents)."""
    from tontaube.direct import framing
    from tests import direct_reference as R

    prompt = {"codes": req["prompt_codes"][None].to(DEV), "lat": req["prompt_lat"][None].to(DEV),
              "code_len": torch.tensor([req["prompt_codes"].shape[0]], device=DEV),
              "lat_len": torch.tensor([req["prompt_lat"].shape[0]], device=DEV)}
    noise = framing.NoiseSource(req["seed"], STEPS, True)
    margins, errors, n_picks = [], [], 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        st = R.Stream(ref, torch.tensor([req["seed"]], device=DEV), prompt=prompt, steps=STEPS)

        def pick(logits, k, seed_add, m_):
            nonlocal n_picks
            n_picks += 1
            lg = logits.float()[0]
            mine = int(picks[k - 1, m_])
            if int(lg.argmax()) != mine:
                margins.append(float(lg.max() - lg[mine]))
            return torch.tensor([mine], device=DEV)

        def sample(cond, start, steps, solver="sde", noise_scale=0.8, churn=1.0, renoise=0.6):
            t = st.n_lat
            block = noise.block(t).to(DEV)
            assert torch.equal(block[0], start[0].float())       # the start noise of latent t
            x = start.float() * noise_scale
            for i in range(steps):
                tau, tau1 = i / steps, (i + 1) / steps
                v = ref.head.forward(x.to(cond.dtype), torch.full(x.shape[:-1], tau, device=DEV), cond).float()
                x1, eps = x + (1.0 - tau) * v, x - tau * v
                if i < steps - 1:
                    eps = math.sqrt(max(0.0, 1.0 - churn ** 2)) * eps + churn * renoise * block[i + 1][None]
                x = tau1 * x1 + (1.0 - tau1) * eps
            mine = lat[t][None].float()
            errors.append(float((x - mine).pow(2).mean().sqrt() / mine.pow(2).mean().sqrt()))
            return mine.clone()

        st._pick = pick
        ref.head.sample = sample
        try:
            for s in range(req["frames"]):
                present = s < req["n_codes"]
                st.push(req["codes"][s:s + 1].to(DEV), torch.tensor([present], device=DEV),
                        req["side"][s:s + 1].to(DEV))
        finally:
            del ref.head.sample
    assert len(errors) == req["n_lat"] and n_picks == 7 * (req["frames"] - 1)
    return margins, errors, n_picks


@pytest.mark.parametrize("graphs", [False, True])
def test_fp32_runtime_is_the_reference(tiny, graphs):
    ref, tensors = tiny
    m = _model(tensors, torch.float32, graphs)
    for seed in (1, 2):
        req = _request(seed, n_lat=20)
        lat, picks = _run(m, req, slot=seed % 2)
        margins, errors, _ = _forced_reference(ref, req, lat, picks, bf16=False)
        assert max(margins, default=0.0) < 1e-3, margins
        assert max(errors) < 2e-3, errors


def test_bf16_graphs_stay_close_to_the_bf16_reference(tiny):
    ref, tensors = tiny
    m = _model(tensors, torch.bfloat16, graphs=True)
    req = _request(3, n_lat=20)
    lat, picks = _run(m, req)
    margins, errors, n_picks = _forced_reference(ref, req, lat, picks, bf16=True)
    assert len(margins) < 0.15 * n_picks, (len(margins), n_picks)
    assert max(margins, default=0.0) < 0.25, margins
    assert float(np.median(errors)) < 0.03 and max(errors) < 0.2, errors


def test_short_prompt_and_slot_reuse(tiny):
    """A slot that held a longer prompt and a full ring serves a shorter prompt as a fresh one does."""
    ref, tensors = tiny
    m = _model(tensors, torch.float32, graphs=True)
    _run(m, _request(4, n_lat=20, prompt_frames=10), slot=0)
    req = _request(5, n_lat=8, prompt_frames=5)
    lat, picks = _run(m, req, slot=0)
    margins, errors, _ = _forced_reference(ref, req, lat, picks, bf16=False)
    assert max(margins, default=0.0) < 1e-3 and max(errors) < 2e-3


def _engine_run(engine, reqs, interleave):
    """Run requests through the engine, feeding their frames in turn (interleave) or one stream after another."""
    from tontaube.direct.package import LatentNorm

    results = [[] for _ in reqs]
    done = [threading.Event() for _ in reqs]
    streams = []
    for i, req in enumerate(reqs):
        prefix = engine.prefix(f"voice{req['seed']}", req["prompt_codes"].numpy(), req["prompt_lat"].numpy()).result(30)
        streams.append(engine.open(prefix, req["seed"], lambda t, raw, i=i: results[i].append((t, raw.clone())),
                                   lambda n, error, i=i: done[i].set()))
    order = [(i, s) for s in range(max(r["n_codes"] for r in reqs)) for i in range(len(reqs))] if interleave else \
        [(i, s) for i in range(len(reqs)) for s in range(reqs[i]["n_codes"])]
    for i, s in order:
        if s < reqs[i]["n_codes"]:
            streams[i].feed(int(reqs[i]["codes"][s]), reqs[i]["side"][s].to(DEV, engine.model.dtype))
    for stream in streams:
        stream.finish()
    for event in done:
        assert event.wait(60)
    assert isinstance(engine.norm, LatentNorm)
    return [torch.stack([raw for _, raw in sorted(r, key=lambda x: x[0])]) for r in results]


def test_engine_streams_do_not_depend_on_their_batch(tiny):
    from tontaube.direct import framing
    from tontaube.direct.engine import DirectEngine
    from tontaube.direct.package import LatentNorm

    _, tensors = tiny
    norm = LatentNorm(np.linspace(-0.5, 0.5, 64, dtype=np.float32), 2.0)
    engine = DirectEngine(_model(tensors, torch.float32, graphs=True, max_streams=3, max_batch=2), norm)
    try:
        reqs = [_request(6, n_lat=12, prompt_frames=10), _request(7, n_lat=9, prompt_frames=5),
                _request(8, n_lat=15, prompt_frames=10)]
        for req in reqs:                                   # whole latents only: the engine ends a stream there
            req["n_codes"] = req["frames"] - 1
            assert framing.n_code_positions(framing.n_latents(req["n_codes"])) <= req["frames"]
        alone = [_engine_run(engine, [req], False)[0] for req in reqs]
        together = _engine_run(engine, reqs, True)
        for a, b, req in zip(alone, together, reqs):
            assert a.shape == b.shape == (framing.n_latents(req["n_codes"]), 64)
            assert float((a - b).abs().max()) < 2e-3 * float(a.abs().max())
        assert len(engine._free) == 3 and not engine._streams
    finally:
        engine.shutdown()


def test_engine_reports_raw_latents_and_reuses_voice_prefixes(tiny):
    from tontaube.direct.engine import DirectEngine
    from tontaube.direct.package import LatentNorm

    _, tensors = tiny
    m = _model(tensors, torch.float32, graphs=True)
    req = _request(9, n_lat=6)
    req["n_codes"] = req["frames"] - 1
    norm = LatentNorm(np.linspace(-0.5, 0.5, 64, dtype=np.float32), 2.0)
    # The engine is given raw prompt latents; the direct run gets exactly what the engine makes of them (both runs
    # are free running, so their inputs have to be the same bits).
    raw_prompt = norm.denormalise(req["prompt_lat"].numpy())
    req["prompt_lat"] = torch.from_numpy(norm.normalise(raw_prompt))
    with torch.inference_mode():
        lat, _ = _run(m, req, slot=1)
    engine = DirectEngine(m, norm)
    try:
        first = engine.prefix("v", req["prompt_codes"].numpy(), raw_prompt).result(30)
        again = engine.prefix("v", req["prompt_codes"].numpy(), raw_prompt).result(30)
        assert again[0] is first[0] and engine.has_prefix("v")
        out, done = [], threading.Event()
        stream = engine.open(first, req["seed"], lambda t, raw: out.append(raw.clone()), lambda n, error: done.set())
        for s in range(req["n_codes"]):
            stream.feed(int(req["codes"][s]), req["side"][s].to(DEV))
        stream.finish()
        assert done.wait(60)
        got = torch.stack(out)
        want = torch.from_numpy(norm.denormalise(lat[:got.shape[0]].float().cpu().numpy()))
        assert got.shape[0] == 6 and float((got - want).abs().max()) < 2e-3
    finally:
        engine.shutdown()


# ------------------------------------------------------------------------------------- graph decoder
def test_engine_stream_with_given_lead_latents_continues_as_the_stream_they_came_from(tiny):
    """A stream that is given another stream's first latents (DirectStream lead) does not generate them and
    produces the same later latents as that stream (same seed, same inputs): the given latents take the place of
    its own as the next frames' input."""
    from tontaube.direct.engine import DirectEngine
    from tontaube.direct.package import LatentNorm

    _, tensors = tiny
    norm = LatentNorm(np.linspace(-0.5, 0.5, 64, dtype=np.float32), 2.0)
    engine = DirectEngine(_model(tensors, torch.float32, graphs=True, max_streams=2, max_batch=2), norm)
    req = _request(11, n_lat=10, prompt_frames=10)
    req["n_codes"] = req["frames"] - 1

    def run(**lead):
        out, done = [], threading.Event()
        prefix = engine.prefix("v", req["prompt_codes"].numpy(), req["prompt_lat"].numpy()).result(30)
        stream = engine.open(prefix, req["seed"], lambda t, raw: out.append((t, raw.clone())),
                             lambda n, error: done.set(), **lead)
        for s in range(req["n_codes"]):
            stream.feed(int(req["codes"][s]), req["side"][s].to(DEV, engine.model.dtype))
        stream.finish()
        assert done.wait(60)
        return stream, out

    try:
        full_stream, full = run(record_lead=3)
        assert [t for t, _ in full] == list(range(len(full))) and len(full_stream.lead_recorded) == 3
        lead = torch.stack(full_stream.lead_recorded).to(DEV)
        _, rest = run(lead=lead)
        assert [t for t, _ in rest] == list(range(3, len(full)))
        for (_, got), (_, want) in zip(rest, full[3:]):
            assert float((got - want).abs().max()) < 2e-3 * float(want.abs().max())
        _, other = run(lead=torch.zeros_like(lead))               # other lead latents: the stream continues differently
        assert float((other[0][1] - full[3][1]).abs().max()) > 1e-2 * float(full[3][1].abs().max())
    finally:
        engine.shutdown()


@pytest.mark.parametrize("lead", [False, True])
def test_engine_segment_restarts_equal_the_offline_replay_and_leave_the_lead_to_the_first_stream(tiny, lead):
    """DirectStream.segment_boundary: a new adapter stream (prefix, frame 0, zero sums, t_abs0 = 3 r / 5 noise) at
    r = ceil(b / 5) * 5, the old one running to frame r; the latents equal an offline run of that algorithm bit for bit
    (an offline replay, boundary rounded up), the stream keeps one decoder-side latent order (global indices),
    the lead belongs to the first stream, a restart at a frame that no code covers, or one the last did, is none."""
    from tontaube.direct import framing
    from tontaube.direct.engine import DirectEngine
    from tontaube.direct.package import LatentNorm

    _, tensors = tiny
    norm = LatentNorm(np.linspace(-0.5, 0.5, 64, dtype=np.float32), 2.0)
    m = _model(tensors, torch.float32, graphs=True, max_streams=2, max_batch=1)
    req = _request(12, n_lat=21, prompt_frames=10)
    K = req["n_codes"] = req["frames"] - 1                     # 35 codes, 21 latents
    raw_prompt = norm.denormalise(req["prompt_lat"].numpy())
    req["prompt_lat"] = torch.from_numpy(norm.normalise(raw_prompt))
    bounds = [7, 12, 14, K - 1]                               # r = 10, 15, (15: the same), 35 = K: no frame there
    starts = sorted({0, *(-(-b // 5) * 5 for b in bounds if 0 < -(-b // 5) * 5 < K)})
    assert starts == [0, 10, 15]
    n_lead = 3 if lead else 0
    lead_lat = torch.randn(n_lead, 64, generator=torch.Generator().manual_seed(5)).to(DEV) if lead else None
    P, n_lat = req["prompt_codes"].shape[0], framing.n_latents(K)
    side = req["side"].to(DEV, m.dtype)

    def offline():
        want = {}
        with torch.inference_mode():
            prefix = m.build_prefix(req["prompt_codes"], req["prompt_lat"])
            for k, r in enumerate(starts):
                end_lat = 3 * starts[k + 1] // 5 if k + 1 < len(starts) else n_lat
                end_frame = framing.readout_pos(end_lat - 1) + 1
                t0 = 3 * r // 5
                m.open_slot(0, prefix)
                noise = framing.NoiseSource(req["seed"], m.sampler.steps, True, t_abs0=t0)
                for s in range(end_frame - r):
                    g = r + s
                    ok = g < K
                    t = m.control(0, 0, s, P, int(req["codes"][g]) if ok else None)
                    given = k == 0 and lead and t is not None and t < n_lead
                    flow = t is not None and not given
                    m.step(1, s >= 1, flow, [side[g] if ok else None], [noise.block(t)] if flow else None)
                    if given:
                        m._last[0].copy_(lead_lat[t])
                    if flow:
                        want[t0 + t] = m._lat[0].clone().cpu()
                        torch.cuda.current_stream().synchronize()
                        m.synchronized()
        return want

    want = offline()
    assert sorted(want) == list(range(n_lead, n_lat))
    engine = DirectEngine(m, norm)
    try:
        prefix = engine.prefix("v", req["prompt_codes"].numpy(), raw_prompt).result(30)
        out, done = [], threading.Event()
        stream = engine.open(prefix, req["seed"], lambda t, raw: out.append((t, raw.clone())),
                             lambda n, error: done.set(), **({"lead": lead_lat, "record_lead": 3} if lead else {}))
        for g in range(K):
            for i, b in enumerate(bounds):
                if b == g:
                    stream.segment_boundary(i + 1)
            stream.feed(int(req["codes"][g]), side[g])
        for i, b in enumerate(bounds):
            if b == K:
                stream.segment_boundary(i + 1)
        stream.finish()
        assert done.wait(60)
        assert [t for t, _ in out] == list(range(n_lead, n_lat))
        for t, raw in out:                                     # the engine hands out raw latents: x * scale + mean
            expected = want[t] * norm.scale + torch.from_numpy(norm.mean)
            assert torch.equal(raw, expected), (t, float((raw - expected).abs().max()))
        assert stream.t_abs0 == 3 * 15 // 5 and [r for _, r, _ in stream.resets] == [K]     # r = K was never run
        assert stream.lead is None and stream.record_lead == 0       # the lead was the first stream's
        # without restarts the same stream differs after the first one (the restarts are not a no-op)
        out2, done2 = [], threading.Event()
        plain = engine.open(prefix, req["seed"], lambda t, raw: out2.append((t, raw.clone())),
                            lambda n, error: done2.set(), **({"lead": lead_lat} if lead else {}))
        for g in range(K):
            plain.feed(int(req["codes"][g]), side[g])
        plain.finish()
        assert done2.wait(60)
        assert [t for t, _ in out2] == [t for t, _ in out]
        head = [t for t, _ in out if t < 6]
        assert all(torch.equal(a[1], b[1]) for a, b in zip(out, out2) if a[0] in head)
        assert not torch.equal(out[-1][1], out2[-1][1])
    finally:
        engine.shutdown()


class _TinyDecoder:
    """A causal streaming decoder with the VibeVoice decoder's cache protocol: a convolution (zero context on the
    first call), a transposed convolution (history grows up to kernel - 1 inputs) and a last convolution."""

    def __init__(self):
        g = torch.Generator().manual_seed(3)
        self.device, self._tontaube_dtype = torch.device(DEV), torch.float32
        self.w1 = torch.randn(8, 64, 3, generator=g).to(DEV) / 8
        self.wt = torch.randn(8, 4, 4, generator=g).to(DEV) / 4
        self.bt = torch.randn(4, generator=g).to(DEV)
        self.w2 = torch.randn(1, 4, 5, generator=g).to(DEV) / 4

    def _conv(self, name, x, weight, cache):
        context = weight.shape[-1] - 1
        state = cache.get(name, None)
        if state is None:
            state = torch.zeros(1, x.shape[1], context, device=x.device)
        x = torch.cat([state, x], 2)
        cache.set(name, None, x[:, :, -context:])
        return F.conv1d(x, weight)

    def _up(self, name, x, cache):
        kernel, stride, n = self.wt.shape[-1], 2, x.shape[2]
        state = cache.get(name, None)
        first = state is None
        full = x if first else torch.cat([state, x], 2)
        out = F.conv_transpose1d(full, self.wt, self.bt, stride=stride)
        out = out[:, :, :out.shape[2] - (kernel - stride)]
        cache.set(name, None, full[:, :, -(kernel - 1):])
        return out if first else out[:, :, -n * stride:]

    def decode(self, latents, cache=None, sample_indices=None, use_cache=False):
        x = self._conv("in", latents, self.w1, cache)
        x = self._up("up", torch.tanh(x), cache)
        return self._conv("out", torch.tanh(x), self.w2, cache)


class _DictCache:
    def __init__(self):
        self.states = {}

    def get(self, name, _):
        return self.states.get(name)

    def set(self, name, _, state):
        self.states[name] = state


def test_high_priority_streams_give_the_same_results(tiny):
    """STREAM_MODEL_HIGH_PRIORITY: the adapter's worker and the graph decoder on high-priority CUDA streams compute
    the same latents and audio (only the order in which the GPU takes their kernels changes)."""
    from tontaube.direct.engine import DirectEngine
    from tontaube.direct.package import LatentNorm
    from tontaube.direct.vv_decode import GraphDecoder

    _, tensors = tiny
    norm = LatentNorm(np.linspace(-0.5, 0.5, 64, dtype=np.float32), 2.0)
    req = _request(6, n_lat=9, prompt_frames=5)
    req["n_codes"] = req["frames"] - 1
    latents = []
    for high in (False, True):
        engine = DirectEngine(_model(tensors, torch.float32, graphs=True, max_streams=2, max_batch=2), norm,
                              high_priority=high)
        try:
            assert (engine._cuda_stream.priority < 0) == high
            latents.append(_engine_run(engine, [req], False)[0])
        finally:
            engine.shutdown()
    assert torch.equal(latents[0], latents[1])
    frames = torch.randn(7, 64, generator=torch.Generator().manual_seed(5))
    audio = []
    for high in (False, True):
        decoder = GraphDecoder(_TinyDecoder(), slots=1, chunks=(3, 1), high_priority=high)
        assert (decoder._stream.priority < 0) == high
        slot = decoder.open()
        audio.append(torch.cat([decoder.decode(frames[:3], slot), decoder.decode(frames[3:4], slot),
                                decoder.decode(frames[4:], slot)], -1))
        decoder.shutdown()
    assert torch.equal(audio[0], audio[1])


def test_graph_decoder_equals_the_streaming_decode_with_growing_states():
    from tontaube.direct.vv_decode import GraphDecoder

    vv = _TinyDecoder()
    decoder = GraphDecoder(vv, slots=2, chunks=(3, 1))
    assert decoder.samples == 2 and len(decoder._layout) == 3
    g = torch.Generator().manual_seed(4)
    streams = [torch.randn(12, 64, generator=g) for _ in range(3)]
    patterns = [[1, 3, 3, 2, 3], [3, 1, 1, 7], [5, 4, 3]]
    with torch.inference_mode():
        want = []
        for frames, pattern in zip(streams, patterns):
            cache, at, parts = _DictCache(), 0, []
            for n in pattern:
                parts.append(vv.decode(frames[at:at + n].t()[None].to(DEV), cache=cache, use_cache=True))
                at += n
            want.append(torch.cat(parts, -1).cpu())
    slots = [decoder.open(), decoder.open()]
    with pytest.raises(RuntimeError, match="slots"):
        decoder.open()
    got = [[], [], []]
    position = [0, 0, 0]
    for step in range(5):                                         # two streams interleaved, each in its own chunks
        for i in (0, 1):
            if step < len(patterns[i]):
                n = patterns[i][step]
                got[i].append(decoder.decode(streams[i][position[i]:position[i] + n], slots[i]))
                position[i] += n
    decoder.close(slots[0])
    assert float(decoder.decode(streams[0][:3], slots[0]).abs().max()) == 0.0   # a late call of a closed stream
    slot = decoder.open()                                         # the freed slot starts from a zero state
    assert slot[0] == slots[0][0]
    at = 0
    for n in patterns[2]:
        got[2].append(asyncio.run(decoder.decode_async(streams[2][at:at + n], slot)))
        at += n
    for a, b in zip(got, want):
        a = torch.cat(a, -1)
        assert a.shape == b.shape and float((a - b).abs().max()) < 1e-5
    assert decoder.decode(streams[0][:0], slot).shape[-1] == 0
    decoder.shutdown()


def test_flow_steps_setting_reaches_the_time_grid_noise_and_graph(tiny, monkeypatch):
    """STREAM_MODEL_FLOW_STEPS: unset keeps sampler.json's count; a set count is the one the time embeddings, the
    noise buffers and the captured flow graph use (graph and eager steps agree for it, and the count changes the
    sample)."""
    import dataclasses

    from tontaube.config import ServerConfig
    from tontaube.direct.model import Sampler

    monkeypatch.delenv("STREAM_MODEL_FLOW_STEPS", raising=False)
    assert ServerConfig().stream_model_flow_steps is None
    monkeypatch.setenv("STREAM_MODEL_FLOW_STEPS", "16")
    assert ServerConfig().stream_model_flow_steps == 16
    for bad in ("0", "-3", "x"):
        monkeypatch.setenv("STREAM_MODEL_FLOW_STEPS", bad)
        with pytest.raises(ValueError, match="STREAM_MODEL_FLOW_STEPS"):
            ServerConfig()
    base = Sampler(steps=24)
    assert dataclasses.replace(base, steps=16) == Sampler(steps=16)    # only the count differs

    _, tensors = tiny
    req = _request(7, n_lat=9)
    results = {}
    for n in (3, 9):
        eager, graph = (_model(tensors, torch.float32, g, steps=n) for g in (False, True))
        assert graph.fl_time.shape[0] == n and graph._noise.shape[0] == n
        lat_e, _ = _run(eager, req)
        lat_g, _ = _run(graph, req)
        torch.testing.assert_close(lat_g, lat_e, rtol=1e-4, atol=1e-4)
        results[n] = lat_g
    assert not torch.allclose(results[3], results[9])


def test_max_voices_setting_bounds_the_voice_prefixes(tiny, monkeypatch):
    """STREAM_MODEL_MAX_VOICES: default 32 (the earlier fixed value); load_engine hands it to the engine, which keeps
    at most that many voice prefixes, least recently used dropped first."""
    import types
    from pathlib import Path

    import tontaube.direct
    from tontaube.config import ServerConfig
    from tontaube.direct.engine import DirectEngine
    from tontaube.direct.package import LatentNorm

    monkeypatch.delenv("STREAM_MODEL_MAX_VOICES", raising=False)
    assert ServerConfig().stream_model_max_voices == 32
    monkeypatch.setenv("STREAM_MODEL_MAX_VOICES", "2")
    assert ServerConfig().stream_model_max_voices == 2
    for bad in ("0", "-1", "x"):
        monkeypatch.setenv("STREAM_MODEL_MAX_VOICES", bad)
        with pytest.raises(ValueError, match="STREAM_MODEL_MAX_VOICES"):
            ServerConfig()

    _, tensors = tiny
    norm = LatentNorm(np.linspace(-0.5, 0.5, 64, dtype=np.float32), 2.0)
    engine = DirectEngine(_model(tensors, torch.float32, graphs=False), norm, max_voices=2)
    try:
        req = _request(12, n_lat=4, prompt_frames=5)
        for key in ("a", "b", "a", "c"):
            engine.prefix(key, req["prompt_codes"].numpy(), req["prompt_lat"].numpy()).result(30)
        assert engine.has_prefix("a") and engine.has_prefix("c") and not engine.has_prefix("b")
    finally:
        engine.shutdown()

    got = {}

    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def capture_graphs(self, sizes):
            pass

        def weight_bytes(self):
            return 0

        def state_bytes(self):
            return 0

    def fake_engine(model, norm, **kwargs):
        got.update(kwargs)
        return "engine"

    sampler = types.SimpleNamespace(steps=STEPS, solver="sde")
    package = types.SimpleNamespace(tensors=dict, config=None, sampler=sampler, norm=norm, path=Path("pkg"))
    monkeypatch.setattr("tontaube.direct.package.read_package", lambda path: package)
    monkeypatch.setattr("tontaube.direct.model.DirectModel", FakeModel)
    monkeypatch.setattr("tontaube.direct.engine.DirectEngine", fake_engine)
    config = types.SimpleNamespace(
        backend="lite", stream_model_path="pkg", stream_model_quant="bf16", stream_model_flow_steps=None,
        stream_model_max_streams=1, max_inflight_requests=1, stream_model_batch=1, stream_model_prompt_seconds=10.0,
        stream_model_max_voices=3, stream_model_high_priority=False)
    assert tontaube.direct.load_engine(config) == "engine" and got["max_voices"] == 3
