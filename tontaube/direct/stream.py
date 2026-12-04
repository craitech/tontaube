"""Streaming requests on the streaming model: text -> CB0 (codes + states) -> latents -> VibeVoice decoder.

One producer task generates the request's CB0 segments; one consumer decodes latents and yields audio.

Segment 0 is fed to the model live: every CB0 token goes to it the moment the CB0 engine has computed its state,
so the first latent exists after three code frames. Its prompt ends with the codes after which the CB0 model
starts to speak (STREAM_MODEL_LEAD_CODES_SHORT, start mode fast), not with the forced silence code alone, so the model
does not spend a step per 80 ms on its lead silence; what silence is left before the first sound is not sent (_LeadTrim). Audio that is already playing cannot be regenerated, so
segment 0 has a single CB0 attempt; its checks still run and a failure is logged. Later segments are generated
ahead of the audio with all of serving's checks and retries, and the kept attempt's codes and states are fed
when the segment is accepted.

STREAM_MODEL_SEGMENT_RESET (default on): text segment k >= 1 starts a new adapter stream (the voice prompt's prefix, frame
counter, code sums and fed-back latent reset; noise and decoder stream continue) at the code frame
r_k = ceil(b_k / 5) * 5, b_k the codes before the segment; the old stream runs on to that frame first (tontaube/direct/engine.py,
DirectStream). Off: one adapter stream per request.

Voice prompt: the reference's first STREAM_MODEL_PROMPT_SECONDS, cut to whole 0.4 s units (5 code frames =
3 latent frames), as DualCodec CB0 + CB1 codes and VibeVoice latents of the same audio. The same CB0 codes are the
CB0 model's prompt. Encodings and the model's prefix KV are cached per reference.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch

from tontaube.config import (
    DUALCODEC_HZ, DUALCODEC_SAMPLE_RATE, FAST_START_CONTROLS, FIRST_SEGMENT_START_MODES, FIRST_SEGMENTS,
    SEMANTIC_VOCAB_SIZE, START_MODE_LEAD_LATENTS, START_MODES,
    STREAM_MODEL_LEAD_CODES_SHORT, STREAM_MODEL_NAME,
)
from tontaube.controls import fixed_controls
from tontaube.direct.framing import CODE_SAMPLES, LATENT_SAMPLES
from tontaube.direct.tap import SegmentCapture
from tontaube.dualcodec_utils import end_fade
from tontaube.logging_utils import get_logger
from tontaube.stream_early_check import active_fraction
from tontaube.stream_lead_trim import OPUS_GRID_SAMPLES, stream_lead_cut
from tontaube.text import ends_sentence, first_segment_pieces
from tontaube.voice_latents import given_voice  # noqa: F401  (moved there: the CPU server has no torch)
from tontaube.utils import (
    VoicePromptError, codes_to_audio_tensor, dc_encode, decode_voice_audio_b64, fit_reference_level,
    load_and_prep_audio,
)
from tontaube.vibevoice_utils import vv_encode

logger = get_logger("stream-model")

UNIT_SAMPLES = 5 * CODE_SAMPLES          # 0.4 s: 5 code frames = 3 latent frames
CHUNK_LATENTS = 3                        # latents per decoded chunk after the first
_END = object()


@dataclass
class StreamVoice:
    cb0: list[int]                       # the prompt's CB0 codes (the CB0 model's voice prompt)
    prefix: tuple                        # DirectEngine.prefix result
    # start mode -> (the mode's lead latents [k, 64] in the model's scale, the decoder's state after them), from
    # the voice's first request in that mode (STREAM_MODEL_LEAD_CACHE)
    leads: dict = field(default_factory=dict)


def _release_cache(tts):
    """STREAM_MODEL_VOICE_EMPTY_CACHE: the caching allocator's free blocks back to the driver. Around a voice encode
    and between its two encoders: each leaves blocks the next cannot reuse, so without it their transients add up."""
    if getattr(tts.config, "stream_model_voice_empty_cache", False) is True and torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_voice(tts, path: str, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """A reference file as (codes int64 [P, 2], raw VibeVoice latents float32 [3 P / 5, 64])."""
    audio = load_and_prep_audio(path)
    n = min(audio.shape[-1], int(seconds * DUALCODEC_SAMPLE_RATE)) // UNIT_SAMPLES * UNIT_SAMPLES
    if n <= 0:
        raise VoicePromptError("the voice reference is shorter than 0.4 seconds")
    audio = fit_reference_level(audio[..., :n])
    with torch.no_grad():
        semantic, acoustic = dc_encode(tts.dc_inference, audio, 2)
        _release_cache(tts)
        latents = vv_encode(tts.vv_tokenizer, audio)
    frames = min(n // CODE_SAMPLES, semantic.shape[-1], acoustic.shape[-1]) // 5 * 5
    if frames <= 0 or latents.shape[1] < frames * 3 // 5:
        raise VoicePromptError("the voice reference could not be encoded")
    codes = torch.stack([semantic[0, 0, :frames], acoustic[0, 0, :frames]], 1).cpu().numpy().astype(np.int64)
    return codes, latents[0, :frames * 3 // 5].float().cpu().numpy()


def encode_latents(tts, voice_audio_b64: str | None = None, voice_tokens: list[list[int]] | None = None,
                   seconds: float | None = None) -> np.ndarray:
    """The `voice_latents` of a reference (/encode_voice): raw VibeVoice latents float32 [frames, 64] of its first
    `seconds` (STREAM_MODEL_PROMPT_SECONDS by default), prepared as encode_voice prepares a reference. From the audio,
    or from DualCodec tokens alone (all rows given, row 0 semantic): decoded to audio and encoded again, for voices
    whose audio is gone. Blocking: call it off the event loop."""
    if seconds is None:
        seconds = getattr(tts.config, "stream_model_prompt_seconds", 10.0)
    temp = None
    try:
        with tts._voice_prompt_lock, torch.no_grad():
            if voice_tokens:
                audio = codes_to_audio_tensor(tts.dc_inference, voice_tokens[0], voice_tokens[1:]).float()
                while audio.dim() < 3:
                    audio = audio.unsqueeze(0)
            else:
                temp = decode_voice_audio_b64(voice_audio_b64, seconds)
                audio = load_and_prep_audio(temp)
            n = min(audio.shape[-1], int(seconds * DUALCODEC_SAMPLE_RATE)) // UNIT_SAMPLES * UNIT_SAMPLES
            if n <= 0:
                raise VoicePromptError("the voice reference is shorter than 0.4 seconds")
            _release_cache(tts)
            latents = vv_encode(tts.vv_tokenizer, fit_reference_level(audio[..., :n]))
            _release_cache(tts)
    finally:
        if temp and os.path.exists(temp):
            os.remove(temp)
    frames = n // CODE_SAMPLES // 5 * 5
    return latents[0, :frames * 3 // 5].float().cpu().numpy()


async def resolve_voice(tts, voice_audio_b64: str | None, voice_path: str | None,
                        voice_tokens: list[list[int]] | None = None, voice_latents=None) -> StreamVoice:
    """The request's voice for the streaming model, from the cache or encoded now (on the event loop, as the
    other routes' voice prompts). `voice_latents` (tontaube.voice_latents.VoiceLatents) with `voice_tokens`: the voice
    as /encode_voice returned it, nothing to encode."""
    if voice_latents is not None:
        rows = repr([list(row) for row in voice_tokens[:2]]) if voice_tokens else ""
        key = "latents:" + hashlib.sha256((voice_latents.data + rows).encode()).hexdigest()
    elif voice_audio_b64:
        key = hashlib.sha256(voice_audio_b64.encode()).hexdigest()
    else:
        key = "path:" + (voice_path or tts.config.default_voice)
    cache: OrderedDict = tts._stream_voices
    voice = cache.get(key)
    if voice is not None:
        cache.move_to_end(key)
        return voice
    seconds = tts.config.stream_model_prompt_seconds
    started = time.perf_counter()
    temp = None
    if voice_latents is not None:
        codes, latents = given_voice(voice_tokens or [], voice_latents.array(), seconds)
    else:
        try:
            with tts._voice_prompt_lock:
                if voice_audio_b64:
                    temp = decode_voice_audio_b64(voice_audio_b64, seconds)
                path = temp or voice_path or tts.config.default_voice
                if not path or not os.path.exists(path):
                    raise VoicePromptError("the requested voice reference could not be found")
                _release_cache(tts)
                codes, latents = encode_voice(tts, path, seconds)
        finally:
            if temp and os.path.exists(temp):
                os.remove(temp)
    prefix = await asyncio.wrap_future(tts.stream_model.prefix(key, codes, latents))
    voice = StreamVoice([int(c) for c in codes[:, 0]], prefix)
    await _warm_cb0(tts, voice.cb0)
    cache[key] = voice
    while len(cache) > min(tts._voice_prompt_cache_max, tts.stream_model.max_voices):   # each holds its KV
        cache.popitem(last=False)
    _release_cache(tts)
    logger.info("Streaming-model voice prompt: %.1f s reference %s in %.2f s", len(voice.cb0) / DUALCODEC_HZ,
                "from voice_tokens + voice_latents" if voice_latents is not None else "encoded",
                time.perf_counter() - started)
    return voice


async def _warm_cb0(tts, cb0: list[int]):
    """One one-token CB0 call over the voice block, so the engine holds the block's KV before the voice's first
    request (STREAM_MODEL_PROMPT_GRAPHS)."""
    from tontaube.direct.tap import StateTap
    from tontaube.engines import SamplingParams

    ctx = tts._cb_ctx(0)
    if getattr(ctx.engine, "prompt_graphs", None) is None:
        return
    block = tts._front_prompt_block(0, cb0, None, ctx.dc_base_id)
    await tts._generate_with_engine(
        ctx.engine, block + [ctx.pad_id], SamplingParams(temperature=0.0, max_tokens=1),
        tap=StateTap(), prefix_len=len(block),
    )


PREROLL_MS = 20                          # most lead silence a stream holds back to wait for the sound (the default
                                         # STREAM_MODEL_LEAD_MS is 5, so it holds 5 ms)


def fast_start_unavailable(tts) -> str | None:
    """Why this server cannot serve start_mode "fast" (None: it can): the CB0 bundle must have its sliders."""
    catalog = getattr(tts, "controls", None)
    for name, value in FAST_START_CONTROLS.items():
        spec = catalog.public_by_name.get(name) if catalog is not None else None
        if spec is None or not 0 <= value < spec.n_bins:
            return f"the CB0 bundle has no slider {name!r} with a step {value}"
    return None


def first_segment_choice(cfg, first_segment: str | None, mode: str) -> str:
    """The request's first segment ("full" or "short"; FIRST_SEGMENTS in tontaube/config.py) under start mode ``mode``.
    None takes the server's STREAM_MODEL_FIRST_SEGMENT, which applies in FIRST_SEGMENT_START_MODES only (natural keeps
    the full first segment); an explicit "short" with another mode is a ValueError."""
    if first_segment is not None and first_segment not in FIRST_SEGMENTS:
        raise ValueError(f"first_segment must be one of {', '.join(FIRST_SEGMENTS)}, got {first_segment!r}")
    if first_segment == "short" and mode not in FIRST_SEGMENT_START_MODES:
        raise ValueError(f'first_segment "short" needs start_mode {" or ".join(FIRST_SEGMENT_START_MODES)}, '
                         f"not {mode!r}")
    choice = first_segment or getattr(cfg, "stream_model_first_segment", "full")
    return choice if mode in FIRST_SEGMENT_START_MODES else "full"


def fast_start_controls(tts, controls, segment_controls, use_system_tag: bool = True) -> dict:
    """The request's sliders under start_mode "fast" (FAST_START_CONTROLS on top). ValueError when the
    server cannot set them or the request sets one of them differently."""
    missing = fast_start_unavailable(tts)
    if missing:
        raise ValueError(f'start_mode "fast" is not available on this server: {missing}')
    if not use_system_tag:
        raise ValueError('start_mode "fast" sets sliders, which need use_system_tag=true')
    return fixed_controls(controls, segment_controls, FAST_START_CONTROLS, 'start_mode "fast"')


class _LeadTrim:
    """STREAM_LEAD_TRIM for a stream of small chunks: the stream starts `padding_ms` (STREAM_MODEL_LEAD_MS) before
    its first sound (the other model's frames and threshold, tontaube/stream_lead_trim.py) and the lead before that is
    never sent. Up to PREROLL_MS the silence waits for the sound; a longer padding's first part goes out as it is
    decoded. sound_at: the first sound's sample position in what was sent (None until it is found)."""

    def __init__(self, padding_ms: int | None):
        self.done = padding_ms is None
        self.held: torch.Tensor | None = None
        self.sent = 0
        self.sound_at: int | None = None
        if not self.done:
            padding = round(DUALCODEC_SAMPLE_RATE * padding_ms / 1000)
            self.preroll = min(padding, round(DUALCODEC_SAMPLE_RATE * PREROLL_MS / 1000))
            self.budget = padding - self.preroll                              # lead silence still to send
            self.keep = self.preroll + round(DUALCODEC_SAMPLE_RATE * 0.02)    # all a later first sound can use

    def push(self, audio: torch.Tensor) -> torch.Tensor | None:
        if self.done:
            return audio
        held = audio if self.held is None else torch.cat([self.held, audio], -1)
        if active_fraction(held) > 0:
            self.done, self.held = True, None
            allowed = 1000 * (self.budget + self.preroll) / DUALCODEC_SAMPLE_RATE
            cut = stream_lead_cut(held, padding_ms=allowed, grid_samples=1)
            self.sound_at = self.sent + stream_lead_cut(held, padding_ms=0, grid_samples=1) - cut
            return held[..., cut:]
        n = min(self.budget, max(0, held.shape[-1] - self.keep))
        out, held = held[..., :n], held[..., n:]
        self.budget -= n
        self.sent += n
        self.held = held if self.budget else held[..., -self.keep:]           # nothing unsent is dropped before
        return out if n else None

    def flush(self) -> torch.Tensor | None:
        held, self.held, self.done = self.held, None, True
        return held


async def generate(
    tts,
    text: str | list[str],
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    frequency_penalty: float | None = None,
    silence_logit_bias: float | None = None,
    seed: int | None = None,
    voice_path: str | None = None,
    voice_audio_b64: str | None = None,
    voice_tokens: list[list[int]] | None = None,
    voice_latents=None,
    prefix_text: str | None = None,
    prefix_tokens: list[list[int]] | None = None,
    max_new_tokens: int | None = None,
    initial_seconds: float | None = None,
    vv_slot: int | None = None,
    text_preprocessor=None,
    language: str,
    tag: str,
    use_system_tag: bool = True,
    controls: dict | str | None = None,
    segment_controls: list | None = None,
    timings: list | None = None,
    start_mode: str | None = None,
    first_segment: str | None = None,
    quality_guard: bool = True,
):
    """Async generator of audio chunks [1, 1, T] (float32, CPU, 24 kHz), each a whole number of 20 ms frames
    except the last. initial_seconds: audio in the first chunk (None: STREAM_MODEL_FIRST_LATENTS frames).
    start_mode: one of START_MODES (tontaube/config.py; None: STREAM_MODEL_START_MODE); ValueError when the request's
    own sliders conflict with the ones "fast" sets. first_segment: "full" or "short" (first_segment_choice; None:
    STREAM_MODEL_FIRST_SEGMENT); "short" cuts the first text piece (tontaube/text.py first_segment_pieces) and gives the
    first window no lookahead when it ends a sentence, else STREAM_MODEL_FIRST_LOOKAHEAD_CHARS."""
    cfg, direct = tts.config, tts.stream_model
    if direct is None:
        raise ValueError(f"model {STREAM_MODEL_NAME} is not loaded on this server")
    if voice_tokens and voice_latents is None:
        raise ValueError(f"model {STREAM_MODEL_NAME} needs the voice reference as audio (voice_audio_b64 or "
                         "voice_path) or voice_tokens with their voice_latents (/encode_voice): it reads VibeVoice "
                         "latents of the reference, which voice_tokens alone do not carry")
    if voice_latents is not None and not voice_tokens:
        raise ValueError("voice_latents go with the voice's voice_tokens")
    if prefix_text or prefix_tokens:
        raise ValueError(f"model {STREAM_MODEL_NAME} does not support prefix_text / prefix_tokens")
    mode = start_mode or cfg.stream_model_start_mode
    if mode not in START_MODES:
        raise ValueError(f"start_mode must be one of {', '.join(START_MODES)}, got {mode!r}")
    short_first = first_segment_choice(cfg, first_segment, mode) == "short"
    lead: list[int] = []                                  # the codes the first segment's prompt ends with
    if mode == "fast":
        controls = fast_start_controls(tts, controls, segment_controls, use_system_tag)
        lead = list(STREAM_MODEL_LEAD_CODES_SHORT)
    started = time.time()
    loop = asyncio.get_running_loop()
    sampling, _, system_tag, _, _ = tts._resolve_params(
        temperature=temperature, top_p=top_p, top_k=top_k, frequency_penalty=frequency_penalty, seed=seed,
        language=language, tag=tag, use_system_tag=use_system_tag,
    )
    voice = await resolve_voice(tts, voice_audio_b64, voice_path, voice_tokens, voice_latents)
    voice_s = time.time() - started
    segments = [text] if isinstance(text, str) else list(text)
    first_lookahead = 50                                  # _text_window's default
    if short_first and segments:
        n_given = len(segments)
        segments, origins = first_segment_pieces(
            segments, cfg.stream_model_first_segment_chars, cfg.stream_model_first_segment_growth,
            digit_weight=4 if text_preprocessor else 1,   # as the server's split (verbalization expands digits)
        )
        if isinstance(segment_controls, list) and len(segment_controls) == n_given:
            segment_controls = [segment_controls[origin] for origin in origins]
        # a first window that ends a sentence goes without lookahead (no pause or join cost was measured there); one
        # that ends mid-sentence keeps STREAM_MODEL_FIRST_LOOKAHEAD_CHARS of the next piece (without, the model
        # sometimes paused for a second at the comma)
        first_lookahead = 0 if ends_sentence(segments[0]) else cfg.stream_model_first_lookahead_chars
        if len(segments) > n_given:
            logger.debug("Short first segment: the first piece cut into pieces of %s characters",
                         [len(piece) for piece in segments[:len(segments) - n_given + 1]])
    if text_preprocessor and segments:
        segments[0] = await text_preprocessor(segments[0])
    _, segment_tags = tts._cb0_system_tags(
        system_tag, len(segments), language, tag, use_system_tag, controls=controls, segment_controls=segment_controls,
    )

    queue: asyncio.Queue = asyncio.Queue()
    decoder = getattr(tts, "stream_decoder", None)       # STREAM_MODEL_GRAPH_DECODE; else the shared decode engine
    # The mode's lead latents: taken from the voice's cache (they are then neither generated nor decoded), or
    # recorded by this stream for the next one.
    n_lead = START_MODE_LEAD_LATENTS[mode] if decoder is not None and cfg.stream_model_lead_cache else 0
    given = voice.leads.get(mode) if n_lead else None
    lead_args = {"lead": given[0]} if given else {"record_lead": n_lead} if n_lead else {}
    decode_slot = decoder.open(*([given[1]] if given else [])) if decoder is not None else None
    try:
        stream = direct.open(
            voice.prefix, seed if seed is not None else random.getrandbits(31),
            lambda t, raw: loop.call_soon_threadsafe(queue.put_nowait, raw),
            lambda n, error: loop.call_soon_threadsafe(queue.put_nowait, error if error is not None else _END),
            **lead_args,
        )
    except BaseException:
        if decoder is not None:
            decoder.close(decode_slot)
        raise
    segment_reset = bool(getattr(cfg, "stream_model_segment_reset", False))
    ctx0 = tts._cb_ctx(0)
    first, last = ctx0.dc_base_id, ctx0.dc_base_id + SEMANTIC_VOCAB_SIZE
    marks: dict[str, float] = {}

    def live(token: int, state: torch.Tensor):           # on the CB0 engine's worker thread
        if first <= token < last:
            marks.setdefault("cb0", time.time() - started)
            stream.feed(token - first, state)

    async def produce():
        from tontaube.cb0_guard import PrevAudioChain

        n_codes = 0
        try:
            previous: list[int] | None = None
            chain = PrevAudioChain(cfg.cb0_ctc_chain_max_cer) if cfg.cb0_drop_bad_prev_audio else None
            for index in range(len(segments)):
                if text_preprocessor and index > 0:
                    segments[index] = await text_preprocessor(segments[index])
                final = index == len(segments) - 1
                capture = SegmentCapture(first, SEMANTIC_VOCAB_SIZE, live if index == 0 else None)
                codes, hit_eos = await tts._generate_semantic_segment(
                    seg_idx=index, segments=segments, prev_chunk_global=previous, sampling=sampling,
                    voice_prompt=(voice.cb0, None), prefix=None, max_new_tokens=max_new_tokens,
                    priority=0 if index == 0 else 10, system_tag=segment_tags[index], stop_at_eos=final,
                    silence_logit_bias=silence_logit_bias, prev_audio=chain,
                    restart_context=chain is not None and chain.drops_context(index),
                    stream_retry_fix=cfg.stream_retry_fix, capture=capture,
                    forced_prefix=lead if index == 0 and lead else None,
                    max_attempts=1 if index == 0 else None,
                    lookahead_chars=first_lookahead if index == 0 else 50,
                    quality_guard=quality_guard,
                )
                states = capture.states(codes)
                if index == 0 and capture.called_at is not None:
                    marks["call"] = capture.called_at - started
                if index > 0:                              # segment 0 was fed live
                    if segment_reset:                      # a new adapter stream at the segment's start (engine.py)
                        stream.segment_boundary(index)
                    for code, state in zip(codes, states):
                        stream.feed(code - first, state)
                elif states and states[-1] is None:
                    stream.feed(codes[-1] - first, None)   # ran into the token limit: its last code has no state
                n_codes += len(codes)
                previous = chain.previous if chain is not None else codes
                if timings is not None:
                    timings.append(("segment", time.time() - started, n_codes / DUALCODEC_HZ))
                if hit_eos and not final:
                    logger.warning("Stopping stream after premature EOS in segment %d", index)
                    break
            stream.finish()
        except BaseException:
            stream.abort()
            raise
        return n_codes

    producer = asyncio.create_task(produce())
    trim = _LeadTrim(cfg.stream_model_lead_ms if cfg.stream_lead_trim else None)
    carry: torch.Tensor | None = None                     # samples past the last whole 20 ms frame
    pending: list = []
    ended = False
    emitted = 0
    decoded = n_lead if given else 0                      # latents behind the decoder's state
    record_at = n_lead if n_lead and not given else None  # this stream fills the voice's lead cache
    want = cfg.stream_model_first_latents
    if initial_seconds is not None:
        want = max(1, round(initial_seconds * DUALCODEC_SAMPLE_RATE / LATENT_SAMPLES))
    try:
        while True:
            while not ended and (len(pending) < want or not queue.empty()):
                item = await queue.get()
                if item is _END:
                    ended = True
                elif isinstance(item, BaseException):
                    raise item
                else:
                    pending.append(item)
                    marks.setdefault("latent", time.time() - started)
            if not pending:
                break
            if record_at is not None and decoded < record_at < decoded + len(pending):
                queue_back, pending = pending[record_at - decoded:], pending[:record_at - decoded]
            else:
                queue_back = []
            frames, pending = torch.stack(pending)[None], queue_back
            if decoder is not None:
                audio = await decoder.decode_async(frames[0], decode_slot)
            else:
                audio = await tts.vv_engine.decode(frames, vv_slot)
            decoded += frames.shape[1]
            if decoded == record_at and len(stream.lead_recorded) >= record_at:
                voice.leads[mode] = (torch.stack(stream.lead_recorded[:record_at]).to(direct.model.device),
                                     decoder.snapshot(decode_slot))
            marks.setdefault("decoded", time.time() - started)
            if ended and queue.empty() and not pending and cfg.decode_end_fix:
                audio = end_fade(audio, cfg.decode_end_fade_ms)
            audio = trim.push(audio)
            if audio is None:
                continue                                  # lead silence: the next latent is decoded as it comes
            want = CHUNK_LATENTS
            if carry is not None:
                audio = torch.cat([carry, audio], -1)
            whole = audio.shape[-1] // OPUS_GRID_SAMPLES * OPUS_GRID_SAMPLES
            carry = audio[..., whole:] if whole < audio.shape[-1] else None
            if whole:
                if not emitted and timings is not None:
                    timings.append(("early", time.time() - started, decoded * LATENT_SAMPLES / DUALCODEC_SAMPLE_RATE))
                marks.setdefault("audio", time.time() - started)
                if trim.sound_at is not None:             # heard by a player that starts with the first bytes
                    marks.setdefault("sound", max(time.time() - started,
                                                  marks["audio"] + trim.sound_at / DUALCODEC_SAMPLE_RATE))
                emitted += whole
                yield audio[..., :whole]
        n_codes = await producer
        tail = [t for t in (trim.flush(), carry) if t is not None and t.shape[-1]]
        if tail:
            emitted += sum(t.shape[-1] for t in tail)
            yield torch.cat(tail, -1)
        if timings is not None:
            timings.append(("end", time.time() - started, n_codes / DUALCODEC_HZ))
        elapsed = time.time() - started
        seconds = decoded * LATENT_SAMPLES / DUALCODEC_SAMPLE_RATE
        logger.info(
            "Streamed %.2fs of audio in %.2fs (RTF %.3f); voice %.0f ms, CB0 call %.0f ms, first CB0 state %.0f ms, "
            "first latent %.0f ms, decoded %.0f ms, first audio %.0f ms, first sound %.0f ms (%.2fs of lead dropped)",
            seconds, elapsed, elapsed / seconds if seconds else 0.0, 1e3 * voice_s, 1e3 * marks.get("call", 0.0),
            1e3 * marks.get("cb0", 0.0), 1e3 * marks.get("latent", 0.0), 1e3 * marks.get("decoded", 0.0),
            1e3 * marks.get("audio", 0.0), 1e3 * marks.get("sound", 0.0), seconds - emitted / DUALCODEC_SAMPLE_RATE,
        )
    finally:
        stream.abort()
        if decoder is not None:
            decoder.close(decode_slot)
        if not producer.done():
            producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)   # its error, if any, was raised above or is moot
