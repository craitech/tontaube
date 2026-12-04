"""The streaming model's request path without a GPU (tontaube/direct: framing, tap, stream; the `model` request field).

Framing: latent t is read at code frame ceil(5 (t + 1) / 3); n codes cover floor(3 n / 5) latents; the noise of a
latent depends on (seed, t) alone and equals the reference sampler's. Tap: every CB0 token is paired with the state
of the step that fed it; the forced first code's state comes from the prefill; an attempt's states are found by its
codes. Stream: segment 0 reaches the model while its CB0 call still runs and has one attempt, later segments are fed
after they are accepted; the audio is the decoder's output for the latents in order, in whole 20 ms chunks plus a
last rest; the first chunk needs STREAM_MODEL_FIRST_LATENTS latents (or streaming_initial_seconds); silent lead is
cut to the lead padding, whose first part is sent with the first latent; a failing model ends the stream with its error; with
STREAM_MODEL_GRAPH_DECODE the latents go to the graph decoder and its slot is always given back. Request: `model` defaults
to the old model, unknown names fail validation, the streaming model is refused on /predict, with voice_tokens or a
prefix, and on a server that did not load it.
"""
import asyncio
import re
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from tontaube.config import MODEL_VERSION, SEMANTIC_VOCAB_SIZE, STREAM_MODEL_NAME
from tontaube.direct import framing
from tontaube.direct import stream as ds
from tontaube.direct.tap import SegmentCapture, StateTap
from tontaube.main import TTSRequest, _model_error, _streaming_option_error

BASE = 1000                       # global id of CB0 code 0 in the fake CB0 model
EOS = 7                           # some non-code token


# ------------------------------------------------------------------------------------------------ framing
def test_latents_are_read_three_times_per_five_code_frames():
    assert [framing.readout_pos(t) for t in range(6)] == [2, 4, 5, 7, 9, 10]
    assert [framing.readout_latent(s) for s in range(11)] == [None, None, 0, None, 1, 2, None, 3, None, 4, 5]
    for n_codes in range(40):
        n_lat = framing.n_latents(n_codes)
        assert n_lat == n_codes * 3 // 5
        assert framing.n_code_positions(n_lat) <= n_codes + 1     # at most one frame past the codes
    assert framing.n_code_positions(0) == 0


def test_noise_is_a_function_of_seed_and_latent_and_matches_the_reference():
    from tests import direct_reference as R

    steps = 6
    a = framing.NoiseSource(11, steps, True, ahead=4)
    b = framing.NoiseSource(11, steps, True, ahead=16)
    blocks = torch.stack([a.block(t) for t in range(10)])
    assert torch.equal(blocks, torch.stack([b.block(t) for t in reversed(range(10))]).flip(0))
    assert not torch.equal(blocks, torch.stack([framing.NoiseSource(12, steps, True).block(t) for t in range(10)]))
    want = R.frame_noise(torch.tensor([11]), torch.arange(10)[None])[0]
    assert torch.allclose(blocks[:, 0], want, atol=1e-6)
    gen = torch.Generator(device="cpu").manual_seed(int(want[3].abs().sum().item() * 1e4) % (2 ** 31 - 1))
    fresh = torch.stack([torch.randn(64, generator=gen) for _ in range(steps - 1)])   # one draw per sampler step
    assert torch.equal(blocks[3, 1:], fresh)
    assert float(framing.NoiseSource(11, steps, False).block(3)[1:].abs().max()) == 0.0


# ---------------------------------------------------------------------------------------------------- tap
def _state(i):
    return torch.full((4,), float(i))


def test_tap_pairs_each_token_with_the_state_of_the_step_that_fed_it():
    seen = []
    tap = StateTap([BASE + 5], lambda token, state: seen.append((token, float(state[0]))))
    assert tap.n_tail == 1
    tap.prefill(torch.stack([_state(0)]), BASE + 1)       # the forced first code's state; the first sampled token
    assert seen == [(BASE + 5, 0.0)]
    tap.step(_state(1), BASE + 2)
    tap.step(_state(2), EOS)
    assert seen == [(BASE + 5, 0.0), (BASE + 1, 1.0), (BASE + 2, 2.0)]
    assert tap.tokens == [BASE + 5, BASE + 1, BASE + 2]   # the last token (EOS) never got a state


def test_capture_finds_the_kept_attempt_by_its_codes():
    capture = SegmentCapture(BASE, SEMANTIC_VOCAB_SIZE)
    for attempt, codes in enumerate(([BASE + 5, BASE + 1], [BASE + 5, BASE + 3, BASE + 4])):
        tap = capture.tap([BASE + 5])
        tap.prefill(torch.stack([_state(10 * attempt)]), codes[1])
        for i, token in enumerate(codes[2:] + [EOS]):
            tap.step(_state(10 * attempt + i + 1), token)
        capture.attempt(codes)
    assert [float(s[0]) for s in capture.states([BASE + 5, BASE + 3, BASE + 4])] == [10.0, 11.0, 12.0]
    assert [float(s[0]) for s in capture.states([BASE + 5, BASE + 1])] == [0.0, 1.0]
    # a call that stopped at its token limit: the last code was sampled but never fed
    tap = capture.tap([BASE + 5])
    tap.prefill(torch.stack([_state(0)]), BASE + 8)
    capture.attempt([BASE + 5, BASE + 8])
    states = capture.states([BASE + 5, BASE + 8])
    assert float(states[0][0]) == 0.0 and states[1] is None
    with pytest.raises(LookupError):
        capture.states([BASE + 1, BASE + 2])                 # codes of no attempt


# ------------------------------------------------------------------------------------------------- stream
class _FakeStream:
    """The model's frame grid with latent t = constant t + 1 (so the decoded audio shows order and gaps)."""

    def __init__(self, engine, on_latent, on_done, lead=None, record_lead=0):
        self.engine, self.on_latent, self.on_done = engine, on_latent, on_done
        self.fed, self.s, self.n, self.aborted = [], 0, 0, False
        self.lead, self.record_lead, self.lead_recorded = lead, record_lead, []

    def _run(self, upto):
        while self.s < upto:
            t = framing.readout_latent(self.s)
            if t is not None:
                if self.engine.fail_at == t:
                    self.on_done(self.n, RuntimeError("model failed"))
                    self.aborted = True
                    return
                if self.lead is not None and t < self.lead.shape[0]:
                    self.s += 1
                    continue                                      # a given lead latent: not generated
                if t < self.record_lead:
                    self.lead_recorded.append(torch.full((64,), float(t + 1)))
                self.on_latent(t, torch.full((64,), float(t + 1) * self.engine.level))
                self.n += 1
            self.s += 1

    def feed(self, code, state):
        self.engine.events.append(("feed", code))
        self.fed.append((code, state))
        if not self.aborted:
            self._run(len(self.fed))

    def segment_boundary(self, segment):
        self.engine.events.append(("boundary", segment, len(self.fed)))

    def finish(self):
        self.engine.events.append(("finish",))
        if not self.aborted:
            self._run(framing.n_code_positions(framing.n_latents(len(self.fed))))
            self.on_done(self.n, None)

    def abort(self):
        self.aborted = True


class _FakeDirect:
    def __init__(self, level=1.0, fail_at=None):
        self.events, self.level, self.fail_at, self.stream = [], level, fail_at, None

    def open(self, prefix, seed, on_latent, on_done, **lead):
        self.stream = _FakeStream(self, on_latent, on_done, **lead)
        self.model = SimpleNamespace(device="cpu")
        return self.stream


class _FakeVV:
    """Decoder: 3200 samples per latent, each at the latent's value / 100."""

    def __init__(self):
        self.calls = []

    async def decode(self, frames, slot):
        self.calls.append(frames.shape[1])
        return (frames[0, :, 0] / 100).repeat_interleave(framing.LATENT_SAMPLES)[None, None]


def _tts(segment_codes, direct, **cfg):
    """A TTSEngine stand-in whose CB0 model emits segment_codes[i] (local codes) for segment i."""
    config = SimpleNamespace(
        default_voice="voice.wav", stream_model_prompt_seconds=10.0, stream_model_first_latents=1,
        stream_lead_trim=False, stream_model_lead_ms=100, stream_model_start_mode="natural", stream_model_lead_cache=True, force_first_silence=True,
        decode_end_fix=False, decode_end_fade_ms=5.0,
        cb0_drop_bad_prev_audio=False, cb0_ctc_chain_max_cer=0.25, stream_retry_fix=True,
    )
    for key, value in cfg.items():
        setattr(config, key, value)
    calls = []

    async def segment(*, seg_idx, capture, max_attempts, voice_prompt, **kwargs):
        calls.append({"index": seg_idx, "max_attempts": max_attempts, "voice": voice_prompt, **kwargs})
        codes = [BASE + c for c in segment_codes[seg_idx]]
        tap = capture.tap(codes[:1])                              # the forced first code sits in the prompt
        tap.prefill(torch.stack([_state(0)]), codes[1])
        for i, token in enumerate(codes[2:] + [EOS]):
            await asyncio.sleep(0)                                # the consumer runs while CB0 decodes
            tap.step(_state(i + 1), token)
        capture.attempt(codes)
        direct.events.append(("segment", seg_idx))
        return codes, kwargs["stop_at_eos"]                       # EOS only where the request ends

    tts = SimpleNamespace(
        config=config, stream_model=direct, vv_engine=_FakeVV(),
        _stream_voices=OrderedDict({"path:voice.wav": ds.StreamVoice([1, 2, 3], ("kv", 5))}),
        _voice_prompt_cache_max=4,
        _resolve_params=lambda **kw: ("sampling", None, "tag", None, None),
        _cb0_system_tags=lambda tag, n, *a, **kw: (None, ["tag"] * n),
        _cb_ctx=lambda cb: SimpleNamespace(dc_base_id=BASE),
        _generate_semantic_segment=segment,
        controls=SimpleNamespace(public_by_name={"pause": SimpleNamespace(n_bins=5)}),   # start mode fast sets `pause`
    )
    return tts, calls


def _collect(tts, text, **kwargs):
    async def run():
        return [chunk async for chunk in ds.generate(tts, text, language="english", tag="conversational", **kwargs)]

    return asyncio.run(run())


def test_stream_feeds_segment_zero_live_and_later_segments_when_accepted():
    codes = [list(range(10, 23)), list(range(30, 42))]            # 13 + 12 = 25 codes -> 15 latents
    direct = _FakeDirect()
    tts, calls = _tts(codes, direct)
    chunks = _collect(tts, ["one.", "two."])
    audio = torch.cat(chunks, -1)[0, 0]
    assert audio.shape[0] == 15 * framing.LATENT_SAMPLES
    want = (torch.arange(1, 16) / 100).repeat_interleave(framing.LATENT_SAMPLES)
    assert torch.allclose(audio, want)                            # every latent once, in order
    assert all(chunk.shape[-1] % 480 == 0 for chunk in chunks[:-1])
    assert tts.vv_engine.calls[0] == 1                            # the first chunk is one latent
    events = direct.events
    first_segment = events.index(("segment", 0))
    assert [e for e in events[:first_segment]] == [("feed", c) for c in codes[0]]       # live, before it returned
    second_segment = events.index(("segment", 1))
    assert events[first_segment + 1:second_segment] == []                              # nothing before acceptance
    assert events[second_segment + 1:] == [("feed", c) for c in codes[1]] + [("finish",)]
    assert [float(state[0]) for _, state in direct.stream.fed[:13]] == [float(i) for i in range(13)]
    assert [call["max_attempts"] for call in calls] == [1, None]
    assert [call["forced_prefix"] for call in calls] == [None, None]     # start mode natural: CB0's own lead
    assert all(call["voice"] == ([1, 2, 3], None) for call in calls)
    assert [call["priority"] for call in calls] == [0, 10]


def test_stream_registers_a_restart_before_each_later_segments_codes_when_segment_reset_is_on():
    codes = [list(range(10, 23)), list(range(30, 42)), list(range(50, 55))]       # 13, 12, 5 codes
    direct = _FakeDirect()
    tts, _ = _tts(codes, direct, stream_model_segment_reset=True)
    _collect(tts, ["one.", "two.", "three."])
    events = direct.events
    assert [e for e in events if e[0] == "boundary"] == [("boundary", 1, 13), ("boundary", 2, 25)]   # b_k: codes before
    assert events.index(("segment", 1)) < events.index(("boundary", 1, 13)) < events.index(("feed", 30))
    assert events.index(("boundary", 2, 25)) < events.index(("feed", 50))
    direct = _FakeDirect()                                         # off
    tts, _ = _tts(codes, direct, stream_model_segment_reset=False)
    _collect(tts, ["one.", "two.", "three."])
    assert not [e for e in direct.events if e[0] == "boundary"]


def test_stream_first_chunk_follows_the_initial_seconds_and_ends_on_whole_latents():
    direct = _FakeDirect()
    tts, _ = _tts([list(range(10, 24))], direct)                  # 14 codes -> 8 latents (the 9th is not whole)
    timings = []
    chunks = _collect(tts, "one.", initial_seconds=0.4, timings=timings)
    assert tts.vv_engine.calls[0] == 3
    assert sum(chunk.shape[-1] for chunk in chunks) == 8 * framing.LATENT_SAMPLES
    assert [event for event, *_ in timings] == ["early", "segment", "end"]


def test_stream_holds_back_silent_lead_and_fades_the_end():
    direct = _FakeDirect()
    tts, _ = _tts([list(range(10, 30))], direct, stream_lead_trim=True, decode_end_fix=True)   # 20 codes -> 12 latents

    async def decode(frames, slot):                               # latents 1..4 silent, the rest at 0.5
        value = torch.where(frames[0, :, 0] > 4.5, 0.5, 0.0)
        return value.repeat_interleave(framing.LATENT_SAMPLES)[None, None]

    tts.vv_engine.decode = decode
    chunks = _collect(tts, "one.")
    audio = torch.cat(chunks, -1)[0, 0]
    lead = int((audio.abs() > 0).nonzero()[0])
    padding = round(24000 * 0.1)
    assert padding <= lead <= padding + 480                       # cut to the padding (20 ms frames, 10 ms hop)
    assert float(chunks[0].abs().max()) == 0.0 and chunks[0].shape[-1] == 1920   # sent after the first latent
    assert audio.shape[0] == 8 * framing.LATENT_SAMPLES + lead
    assert float(audio[-1]) == 0.0 and float(audio[-200]) > 0.0   # end fade


def test_stream_with_a_short_lead_sends_nothing_before_the_sound_and_puts_the_lead_codes_into_the_prompt():
    direct = _FakeDirect()
    tts, calls = _tts([list(range(10, 30)), list(range(40, 50))], direct, stream_lead_trim=True,
                      stream_model_lead_ms=20, stream_model_start_mode="fast")

    async def decode(frames, slot):                               # latents 1..4 silent, the rest at 0.5
        tts.vv_engine.calls.append(frames.shape[1])
        value = torch.where(frames[0, :, 0] > 4.5, 0.5, 0.0)
        return value.repeat_interleave(framing.LATENT_SAMPLES)[None, None]

    tts.vv_engine.decode = decode
    chunks = _collect(tts, ["one.", "two."])
    audio = torch.cat(chunks, -1)[0, 0]
    lead = int((audio.abs() > 0).nonzero()[0])
    assert 480 <= lead <= 480 + 480                               # 20 ms before the sound (20 ms frames, 10 ms hop)
    assert float(chunks[0].abs().max()) > 0.0                     # the first chunk already holds the sound
    assert tts.vv_engine.calls[:5] == [1, 1, 1, 1, 1]             # one latent per call until the sound is found
    assert calls[0]["forced_prefix"] == [3716, 12733]             # segment 0 only: its lead is in the prompt
    assert calls[1]["forced_prefix"] is None


def test_stream_uses_the_graph_decoder_when_the_server_has_one():
    class Decoder:
        def __init__(self):
            self.calls, self.closed = [], []

        def open(self):
            return (0, 0)

        def close(self, handle):
            self.closed.append(handle)

        async def decode_async(self, frames, handle):
            self.calls.append((tuple(frames.shape), handle))
            return (frames[:, 0] / 100).repeat_interleave(framing.LATENT_SAMPLES)[None, None]

    direct = _FakeDirect()
    tts, _ = _tts([list(range(10, 25))], direct)                  # 15 codes -> 9 latents
    tts.stream_decoder = Decoder()
    audio = torch.cat(_collect(tts, "one."), -1)[0, 0]
    assert torch.allclose(audio, (torch.arange(1, 10) / 100).repeat_interleave(framing.LATENT_SAMPLES))
    assert tts.vv_engine.calls == [] and tts.stream_decoder.calls[0] == ((1, 64), (0, 0))
    assert tts.stream_decoder.closed == [(0, 0)]
    direct.open = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no slot"))
    with pytest.raises(RuntimeError, match="no slot"):
        _collect(tts, "one.")
    assert tts.stream_decoder.closed == [(0, 0), (0, 0)]          # the decoder slot is given back


def test_fast_mode_keeps_a_voices_lead_latent_and_decoder_state_for_the_next_stream():
    class Decoder:
        def __init__(self):
            self.calls, self.opened = [], []

        def open(self, state=None):
            self.opened.append(state)
            return (0, len(self.opened))

        def close(self, handle):
            pass

        def snapshot(self, handle):
            return ("state after", sum(n for n, h in self.calls if h == handle))

        async def decode_async(self, frames, handle):
            self.calls.append((frames.shape[0], handle))
            return (frames[:, 0] / 100).repeat_interleave(framing.LATENT_SAMPLES)[None, None]

    direct = _FakeDirect()
    tts, _ = _tts([list(range(10, 25))], direct, stream_model_start_mode="fast")       # 15 codes -> 9 latents
    tts.stream_decoder = Decoder()
    voice = next(iter(tts._stream_voices.values()))
    first = torch.cat(_collect(tts, "one.", initial_seconds=0.6), -1)[0, 0]            # asks for 5 latents at once
    assert direct.stream.record_lead == 1 and direct.stream.lead is None
    latents, state = voice.leads["fast"]
    assert latents.shape == (1, 64) and [float(row[0]) for row in latents] == [1.0]
    assert state == ("state after", 1)                            # taken exactly after the first latent
    assert torch.allclose(first, (torch.arange(1, 10) / 100).repeat_interleave(framing.LATENT_SAMPLES))
    second = torch.cat(_collect(tts, "one."), -1)[0, 0]           # the next stream starts behind the lead
    assert direct.stream.lead is latents and direct.stream.record_lead == 0
    assert tts.stream_decoder.opened == [None, state]
    assert torch.allclose(second, (torch.arange(2, 10) / 100).repeat_interleave(framing.LATENT_SAMPLES))
    _collect(tts, "one.", start_mode="natural")                   # the model's own lead: nothing given or kept
    assert direct.stream.lead is None and direct.stream.record_lead == 0 and set(voice.leads) == {"fast"}
    tts.config.stream_model_lead_cache = False
    _collect(tts, "one.")
    assert direct.stream.lead is None and direct.stream.record_lead == 0


def test_stream_ends_with_the_models_error():
    direct = _FakeDirect(fail_at=4)
    tts, _ = _tts([list(range(10, 30))], direct)
    with pytest.raises(RuntimeError, match="model failed"):
        _collect(tts, "one.")
    assert direct.stream.aborted


def test_stream_refuses_what_the_model_cannot_take():
    direct = _FakeDirect()
    tts, _ = _tts([list(range(10, 20))], direct)
    with pytest.raises(ValueError, match="voice reference as audio"):
        _collect(tts, "one.", voice_tokens=[[1, 2]])
    with pytest.raises(ValueError, match="prefix"):
        _collect(tts, "one.", prefix_text="before")
    tts.stream_model = None
    with pytest.raises(ValueError, match="not loaded"):
        _collect(tts, "one.")


def test_lead_trim_sends_the_padding_first_and_drops_the_rest_of_the_lead():
    def lead(parts):
        audio = torch.cat([p for p in parts if p is not None], -1)[0, 0]
        return int((audio.abs() > 0).nonzero()[0]), audio.shape[0]

    silence, sound = torch.zeros(1, 1, 3200), torch.full((1, 1, 3200), 0.5)
    trim = ds._LeadTrim(100)
    first = trim.push(silence)                                    # 133 ms of silence: 80 ms of it go out at once
    assert first.shape[-1] == 2400 - 480 and float(first.abs().max()) == 0.0
    assert trim.push(silence) is None and trim.push(silence) is None      # the rest of the lead is dropped
    out = [first, trim.push(sound), trim.push(sound)]
    onset, total = lead(out)
    assert 2400 <= onset <= 2400 + 480 and total == onset + 6400  # 100 ms before the sound (10 ms frame hops)
    assert trim.held is None and trim.push(silence).shape[-1] == 3200     # later silence passes

    early = ds._LeadTrim(250)                                     # the sound comes before the padding is used up
    out = [early.push(silence), early.push(sound)]
    onset, total = lead(out)
    assert onset == 3200 and total == 6400                        # nothing was dropped

    short = ds._LeadTrim(10)                                      # padding below the pre-roll: nothing to send early
    assert short.push(silence) is None
    onset, _ = lead([short.push(sound)])
    assert 240 <= onset <= 240 + 480

    silent = ds._LeadTrim(100)
    parts = [silent.push(torch.zeros(1, 1, 1000)), silent.flush()]
    assert sum(p.shape[-1] for p in parts if p is not None) == 1000       # a silent stream still gets its rest
    off = ds._LeadTrim(None)
    assert off.push(torch.zeros(1, 1, 10)).shape[-1] == 10


# ------------------------------------------------------------------------------------------------ request
def test_model_field_defaults_to_the_old_model_and_names_are_checked():
    assert TTSRequest(text="x").model == MODEL_VERSION
    assert TTSRequest(text="x", model=STREAM_MODEL_NAME).model == STREAM_MODEL_NAME
    with pytest.raises(ValidationError, match="unknown model"):
        TTSRequest(text="x", model="TontaubeV9")


def test_start_mode_fast_selects_the_short_start_and_owns_its_sliders():
    direct = _FakeDirect()
    tts, calls = _tts([list(range(10, 30)), list(range(40, 50))], direct, stream_model_start_mode="fast")
    seen = []
    tts._cb0_system_tags = lambda tag, n, *a, controls=None, segment_controls=None: (
        seen.append((controls, segment_controls)) or (None, ["tag"] * n))
    _collect(tts, ["one.", "two."], start_mode="fast", controls={"rate": 1, "pause": 3})
    assert calls[0]["forced_prefix"] == [3716, 12733] and calls[1]["forced_prefix"] is None
    assert seen == [({"rate": 1, "pause": 3}, None)]
    _collect(tts, "one.")                                         # no start_mode: the server's default, here fast
    assert calls[-1]["forced_prefix"] == [3716, 12733] and seen[-1] == ({"pause": 3}, None)
    _collect(tts, "one.", start_mode="natural")
    assert calls[-1]["forced_prefix"] is None and seen[-1] == (None, None)
    for kwargs, word in (({"controls": {"pause": 1}}, "pause=1"), ({"controls": "<|ctrl_rate_01|>"}, "token string"),
                         ({"segment_controls": [{"pause": None}]}, "segment_controls[0]"),
                         ({"use_system_tag": False}, "use_system_tag"), ({"start_mode": "quick"}, "start_mode")):
        with pytest.raises(ValueError, match=re.escape(word)):
            _collect(tts, "one.", **{"start_mode": "fast", **kwargs})
    tts.controls = None                                           # a CB0 bundle without sliders
    with pytest.raises(ValueError, match="no slider 'pause'"):
        _collect(tts, "one.", start_mode="fast")


def test_start_mode_request_errors_are_coded():
    sliders = SimpleNamespace(public_by_name={"pause": SimpleNamespace(n_bins=5)})

    def engine(default="natural", controls=sliders):
        return SimpleNamespace(stream_model=object(), controls=controls,
                               config=SimpleNamespace(stream_model_start_mode=default))

    ok = TTSRequest(text="x", model=STREAM_MODEL_NAME, start_mode="fast", controls={"rate": 3, "pause": 3})
    assert _streaming_option_error(ok, "mp3") is None and _model_error(ok, engine()) is None
    assert TTSRequest(text="x").start_mode is None
    for retired in ("quick", "fastest"):                          # only natural and fast exist
        with pytest.raises(ValidationError, match="'natural' or 'fast'"):
            TTSRequest(text="x", model=STREAM_MODEL_NAME, start_mode=retired)
    assert _streaming_option_error(TTSRequest(text="x", start_mode="fast"), "opus").code == "start_mode_unsupported"
    conflicts = [
        dict(text="x", controls={"pause": 2}), dict(text="x", controls="<|ctrl_pause_03|>"),
        dict(text=["a", "b"], segment_controls=[None, {"pause": 4}]), dict(text="x", use_system_tag=False),
    ]
    for fields in conflicts:
        req = TTSRequest(model=STREAM_MODEL_NAME, start_mode="fast", **fields)
        assert _model_error(req, engine()).code == "start_mode_conflict", fields
        plain = TTSRequest(model=STREAM_MODEL_NAME, **fields)     # the same request under a server default
        assert _model_error(plain, engine("fast")).code == "start_mode_conflict", fields
        assert _model_error(plain, engine()) is None
        assert _model_error(TTSRequest(model=STREAM_MODEL_NAME, start_mode="natural", **fields), engine("fast")) is None
    assert _model_error(ok, engine(controls=None)).code == "start_mode_unsupported"


def test_streaming_model_request_errors_are_coded():
    req = TTSRequest(text="x", model=STREAM_MODEL_NAME)
    assert _streaming_option_error(req, "mp3") is None
    error = _streaming_option_error(TTSRequest(text="x", model=STREAM_MODEL_NAME, voice_tokens=[[1, 2]]), "mp3")
    assert error.code == "model_voice_tokens_unsupported"
    error = _streaming_option_error(TTSRequest(text="x", model=STREAM_MODEL_NAME, prefix_text="before"), "mp3")
    assert error.code == "model_prefix_unsupported"
    assert _model_error(req, SimpleNamespace(stream_model=object())) is None
    assert _model_error(req, SimpleNamespace(stream_model=None)).code == "model_not_loaded"
    assert _model_error(TTSRequest(text="x"), SimpleNamespace(stream_model=None)) is None


def test_verbalization_runs_on_segment_zero_before_generation_and_later_segments_just_in_time():
    """/stream with Turbo and a verbalizer (use_verbalization / verbalizer): the first segment is verbalized before the
    model sees anything, each later one only when its turn comes (while the audio before it is already playing), and
    the CB0 model reads the verbalized text."""
    direct = _FakeDirect()
    tts, calls = _tts([list(range(10, 23)), list(range(30, 42)), list(range(50, 60))], direct)

    async def verbalize(segment):
        direct.events.append(("verbalize", segment))
        return segment.replace("5", "five")

    chunks = _collect(tts, ["It is 5.", "Then 5 more.", "Last 5."], text_preprocessor=verbalize)
    assert chunks
    events = direct.events
    marks = [e for e in events if e[0] in ("verbalize", "segment")]
    assert marks == [("verbalize", "It is 5."), ("segment", 0), ("verbalize", "Then 5 more."), ("segment", 1),
                     ("verbalize", "Last 5."), ("segment", 2)]
    assert events[0] == ("verbalize", "It is 5.")                       # before the first code is fed
    assert [call["segments"][call["index"]] for call in calls] == ["It is five.", "Then five more.", "Last five."]
