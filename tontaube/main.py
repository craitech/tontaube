"""HTTP API for Tontaube text-to-speech inference."""
import asyncio
import math
import os
import multiprocessing
from importlib.metadata import PackageNotFoundError, version as package_version

if multiprocessing.get_start_method(allow_none=True) is None:
    multiprocessing.set_start_method('spawn')

import base64
import contextlib
from contextlib import asynccontextmanager
import io
import json
from pathlib import Path
import secrets
import time
from typing import Literal

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from pydub import AudioSegment
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from tontaube.config import (
    ACOUSTIC_VOCAB_SIZE,
    FAST_START_CONTROLS,
    MOSSFORMER2_POSTPROCESS_DEFAULT,
    DEFAULT_LANGUAGE,
    DEFAULT_TAG,
    DEFAULT_STREAMING_INITIAL_SECONDS,
    DUALCODEC_CODEC_ID,
    DUALCODEC_HZ,
    DUALCODEC_MAX_CODEBOOKS,
    DUALCODEC_SAMPLE_RATE,
    MAX_STREAMING_INITIAL_SECONDS,
    MAX_PREFIX_TOKENS_PER_ROW,
    MAX_REQUEST_TEXT_CHARS,
    MAX_REQUEST_TEXT_SEGMENTS,
    MAX_SEMANTIC_TOKENS_PER_CHUNK,
    MAX_TEXT_CHARS_PER_CHUNK,
    MAX_VOICE_PROMPT_TOKENS,
    MAX_VOICE_REFERENCE_B64_CHARS,
    MERGE_SHORT_CLIENT_SEGMENTS,
    MERGE_SHORT_PIECES,
    MODEL_NAMES,
    canonical_model_name,
    MODEL_VERSION,
    N_CODEBOOKS,
    NO_SHORT_FINAL_SENTENCE,
    VERBALIZER_CONTEXTUAL,
    VERBALIZER_MODES,
    VERBALIZER_OFF,
    VERBALIZER_RULES,
    SEMANTIC_VOCAB_SIZE,
    MAX_SEMANTIC_TOKENS_PER_CHUNK,
    STREAM_AUTO_MIN_INITIAL_SECONDS,
    STREAM_CALIBRATION,
    STREAM_CALIBRATION_MARGIN,
    STREAM_CALIBRATION_WARNING,
    STREAM_MODEL_NAME,
    STREAMING_DC_PAD_TOKENS,
    MIN_STREAMING_INITIAL_SECONDS,
    STREAMING_DC_PAD_TOKENS,
    STREAMING_SECONDS_QUANTUM,
    BUNDLED_VOICE_PATH,
    TTS_MODEL,
    LITE_ON_CPU,
    STREAM_MODEL_SAMPLE_RATE,
    VOICE_AUDIO_EXTENSIONS,
    ServerConfig,
    normalize_language,
)
from tontaube.flash import EngineBusy, UnsupportedOption
from tontaube.priority_gate import get_gate
from tontaube.logging_utils import get_logger
from tontaube.model.text_vocab import clean_text, strip_markup, strip_separators
from tontaube.text import (
    MAX_MERGED_PIECE_CHARS,
    merge_short_pieces,
    sanitize_text_for_tts,
    split_long_text,
)
from tontaube.voice_catalog import VoicePromptError
from tontaube.voice_latents import VoiceLatents, pack_voice_latents

logger = get_logger("api")

try:
    API_VERSION = package_version("tontaube")
except PackageNotFoundError:
    API_VERSION = "1.0.0"


def _device_label(engine) -> str:
    """Where the loaded model runs, for clients (GET /controls `device`): "GPU (<name>)" or "CPU (<n> threads)"."""
    try:
        on_cpu = LITE_ON_CPU
        if _flash():
            from tontaube import flash
            on_cpu = flash.device() == "cpu"
        if on_cpu:
            threads = sum(_engine_threads(e) for e in getattr(engine, "engines", []))
            return f"CPU ({threads} threads)" if threads else "CPU"
        import torch
        return f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "GPU"
    except Exception:                      # informational only
        return "unknown"


def _engine_threads(engine) -> int:
    """The threads of a CPU engine (Flash: info["threads"]; Turbo: its three pools)."""
    info = getattr(engine, "info", None) or {}
    return int(info.get("threads") or sum(int(info.get(k, 0)) for k in ("threads_cb0", "threads_adapter", "threads_decoder")))


def _flash() -> bool:
    """TTS_MODEL=flash: the server runs TontaubeV1.1 Flash (tontaube/flash.py) instead of TontaubeV1.1."""
    return TTS_MODEL == "flash"


def _turbo_cpu() -> bool:
    """TTS_MODEL=turbo on the CPU: the server runs TontaubeV1.1 Turbo alone on the native engine (tontaube/turbo_cpu.py).
    (Turbo on the GPU is the base server with STREAM_MODEL_ONLY=1 and takes none of these paths.)"""
    return TTS_MODEL == "turbo" and LITE_ON_CPU


async def _get_engine():
    if _turbo_cpu():
        from tontaube.turbo_cpu import get_engine
    elif _flash():
        from tontaube.flash import get_engine
    else:
        from tontaube.inference import get_engine

    return await get_engine()


def _unload_engine() -> None:
    if _turbo_cpu():
        from tontaube.turbo_cpu import unload_engine
    elif _flash():
        from tontaube.flash import unload_engine
    else:
        from tontaube.inference import unload_engine

    unload_engine()


def _ensure_punctuation(text: str) -> str:
    """Append a period if text doesn't end with punctuation."""
    t = text.rstrip()
    if t and t[-1] not in ".!?;:,":
        return t + "."
    return text


def _prepare_raw_text(text: str | list[str]) -> str | list[str]:
    segments = text if isinstance(text, list) else [text]
    if not any(char.isalnum() for segment in segments for char in clean_text(strip_separators(strip_markup(segment)))):
        raise TTSRequestOptionError(
            "text contains no characters the model can read (Latin-script letters of the "
            "supported languages, digits and common punctuation)"
        )
    if isinstance(text, list):
        prepared = list(text)
        prepared[-1] = _ensure_punctuation(prepared[-1])
        return prepared
    return _ensure_punctuation(text)


def _trim_boundary_silence(
    audio,
    *,
    padding_ms: int,
    silence_threshold_dbfs: float = -50.0,
    headroom_db: float = 0.0,
    lead_padding_ms: int | None = None,
    sample_rate: int = DUALCODEC_SAMPLE_RATE,
):
    """Trim excess edge silence while preserving all internal pauses.

    silence_threshold_dbfs is at the decoder's own level. For audio already
    scaled by OUTPUT_HEADROOM_DB, pass that headroom: the threshold moves
    down by the same dB, so the trim points do not depend on the headroom.
    headroom_db=0 is the old threshold.
    """
    bounds = _trim_bounds(
        audio, padding_ms=padding_ms, silence_threshold_dbfs=silence_threshold_dbfs,
        headroom_db=headroom_db, lead_padding_ms=lead_padding_ms, sample_rate=sample_rate,
    )
    return audio if bounds is None else audio[..., bounds[0]:bounds[1]]


def _trim_bounds(
    audio,
    *,
    padding_ms: int,
    silence_threshold_dbfs: float = -50.0,
    headroom_db: float = 0.0,
    lead_padding_ms: int | None = None,
    sample_rate: int = DUALCODEC_SAMPLE_RATE,
) -> tuple[int, int] | None:
    """_trim_boundary_silence's kept samples [start, end), or None (audio unchanged). audio: a torch tensor or a
    numpy array (TontaubeV1.1 Flash)."""
    if padding_ms < 0 or audio.shape[-1] == 0:
        return None

    if isinstance(audio, np.ndarray):
        mono_power = np.square(audio.reshape(-1, audio.shape[-1]), dtype=np.float32).mean(axis=0)
    else:
        mono_power = audio.detach().float().reshape(-1, audio.shape[-1]).square().mean(dim=0)
    frame_samples = max(1, round(sample_rate * 0.02))
    hop_samples = max(1, round(sample_rate * 0.01))
    if len(mono_power) < frame_samples:
        return None

    threshold = 10.0 ** ((silence_threshold_dbfs - headroom_db) / 20.0)
    if isinstance(mono_power, np.ndarray):
        frame_rms = np.sqrt(sliding_window_view(mono_power, frame_samples)[::hop_samples].mean(axis=-1))
        active = frame_rms >= threshold
        loud_tail = lambda covered: np.sqrt(mono_power[covered:].mean()) >= threshold  # noqa: E731
    else:
        frame_rms = mono_power.unfold(0, frame_samples, hop_samples).mean(dim=-1).sqrt()
        active = (frame_rms >= threshold).cpu().numpy()
        loud_tail = lambda covered: bool(mono_power[covered:].mean().sqrt() >= threshold)  # noqa: E731
    active_frames = np.flatnonzero(active)
    if len(active_frames) == 0:
        return None

    padding_samples = round(sample_rate * padding_ms / 1000)
    # Retain the entire active frames, including at zero requested padding.
    # Frame centers would otherwise cut into the start and end of speech.
    first_sample = int(active_frames[0]) * hop_samples
    last_sample = int(active_frames[-1]) * hop_samples + frame_samples
    # unfold omits a partial final hop; retain it if it contains signal.
    covered = (len(frame_rms) - 1) * hop_samples + frame_samples
    if covered < len(mono_power) and loud_tail(covered):
        last_sample = len(mono_power)
    lead_samples = padding_samples if lead_padding_ms is None else round(sample_rate * max(0, lead_padding_ms) / 1000)
    start = max(0, first_sample - lead_samples)
    end = min(audio.shape[-1], last_sample + padding_samples)
    return start, end


def _encode_audio(
    audio,
    output_format: str,
    bitrate: str,
    sample_rate: int = DUALCODEC_SAMPLE_RATE,
) -> tuple[bytes, str]:
    wav_buffer = io.BytesIO()
    sf.write(
        wav_buffer,
        audio.T if isinstance(audio, np.ndarray) else audio.cpu().squeeze(0).numpy().T,
        sample_rate,
        format="WAV",
    )
    wav_bytes = wav_buffer.getvalue()
    if output_format == "wav":
        return wav_bytes, "audio/wav"

    encoded = io.BytesIO()
    AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav").export(
        encoded,
        format=output_format,
        bitrate=bitrate,
    )
    mime_type = "audio/mpeg" if output_format == "mp3" else "audio/ogg; codecs=opus"
    return encoded.getvalue(), mime_type


def _apply_mossformer2_postprocessing(
    audio, input_sample_rate: int, *, headroom_db: float = 0.0, cuts_out: list | None = None,
):
    """Load and run the optional enhancer outside the async event loop.

    headroom_db: the OUTPUT_HEADROOM_DB already applied to `audio`; the pause
    cap lowers its fixed thresholds by it. cuts_out: receives the pause cap's
    applied (left, right, width) cuts in input samples (include_timestamps).
    """
    from tontaube.mossformer2_postprocessor import (
        MOSSFORMER2_SAMPLE_RATE,
        get_mossformer2_postprocessor,
    )

    enhanced = get_mossformer2_postprocessor().process(
        audio, input_sample_rate, headroom_db=headroom_db,
        **({"cuts_out": cuts_out} if cuts_out is not None else {}),
    )
    return enhanced, MOSSFORMER2_SAMPLE_RATE


class _InstancesRequest(BaseModel):
    """Request body that also accepts the `{"instances": [request]}` envelope."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def unwrap_instances_envelope(cls, value):
        if isinstance(value, dict) and "instances" in value:
            instances = value.get("instances")
            if not isinstance(instances, list) or len(instances) != 1:
                raise ValueError("instances must contain exactly one request")
            return instances[0]
        return value


def _verbalizer_name(value: str | None) -> str | None:
    """A request's `verbalizer`, lower-cased; ValueError (a 422) for a name that is none of VERBALIZER_MODES."""
    if value is None:
        return None
    mode = value.strip().lower()
    if mode not in VERBALIZER_MODES:
        raise ValueError(f"unknown verbalizer {value!r}; expected one of {', '.join(VERBALIZER_MODES)}")
    return mode


class TTSRequest(_InstancesRequest):
    text: str | list[str]
    model: str = Field(
        default=MODEL_VERSION,
        description=(
            f"Model to generate with: {MODEL_VERSION!r} (default), or {STREAM_MODEL_NAME!r} on the streaming "
            "routes of a server that loads it (STREAM_MODEL_PATH). Turbo starts the audio after "
            "a few tokens; it takes the voice reference as audio (voice_audio_b64 or voice_path) and supports "
            "neither voice_tokens nor prefix_text / prefix_tokens."
        ),
    )

    @field_validator('model')
    @classmethod
    def known_model(cls, value: str) -> str:
        value = canonical_model_name(value)   # deprecated names ("TontaubeV1.1-stream") map to the current one
        if value not in MODEL_NAMES:
            raise ValueError(f"unknown model {value!r}; expected one of {', '.join(MODEL_NAMES)}")
        return value

    @field_validator('verbalizer')
    @classmethod
    def known_verbalizer(cls, value: str | None) -> str | None:
        return _verbalizer_name(value)

    @field_validator('text')
    @classmethod
    def text_not_empty(cls, v):
        if isinstance(v, str):
            if not v.strip():
                raise ValueError('text must not be empty')
            total_chars = len(v)
        else:
            if not v or any(not s.strip() for s in v):
                raise ValueError('text must not be empty')
            if len(v) > MAX_REQUEST_TEXT_SEGMENTS:
                raise ValueError(
                    f'text must contain at most {MAX_REQUEST_TEXT_SEGMENTS} segments'
                )
            total_chars = sum(len(segment) for segment in v)
        if total_chars > MAX_REQUEST_TEXT_CHARS:
            raise ValueError(
                f'text must contain at most {MAX_REQUEST_TEXT_CHARS} characters'
            )
        return v
    temperature: float | None = Field(
        default=None,
        ge=0,
        le=2,
        description=(
            "CB0 sampling temperature; omitted = server default 0.7. Lower favors "
            "correctness, higher expression."
        ),
    )
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=-1)
    frequency_penalty: float | None = Field(
        default=None, ge=-2, le=2, description="CB0 frequency penalty; omitted = server default 0.1.",
    )
    silence_logit_bias: float | None = Field(
        default=None,
        ge=-10,
        le=10,
        description=(
            "Base logit bias applied to the CB0 silence-collapse token group. "
            "Negative values suppress silence; omitted uses the server default."
        ),
    )
    seed: int | None = Field(default=None, ge=0)
    voice_path: str | None = Field(
        default=None,
        description="Audio path inside the server's configured VOICE_PATH root. On the CPU server: the sample file of a "
                    "preset voice (for example samples/Juri.mp3); any other path is refused.",
    )
    voice_audio_b64: str | None = Field(
        default=None,
        max_length=MAX_VOICE_REFERENCE_B64_CHARS,
        validation_alias=AliasChoices("voice_audio_b64", "voice_opus_b64"),
        description="Base64-encoded voice-reference audio in any FFmpeg-supported format.",
    )
    voice_tokens: list[list[int]] | None = None
    voice_latents: VoiceLatents | None = Field(
        default=None,
        description=(
            f"With `voice_tokens`: the voice's latents as /encode_voice returns them. {STREAM_MODEL_NAME!r} on "
            "/stream and /ws/stream reads them (without them it needs the voice as audio); the other models and "
            "routes ignore them."
        ),
    )

    prefix_text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS_PER_CHUNK)
    prefix_tokens: list[list[int]] | None = None
    max_new_tokens: int | None = Field(
        default=None,
        ge=50,
        le=MAX_SEMANTIC_TOKENS_PER_CHUNK,
        description=(
            "Total CB0 semantic-token budget for each text chunk, including "
            "the forced initial-silence token and any streaming early prefix. "
            "The 400-token ceiling corresponds to 32 seconds at 12.5 Hz."
        ),
    )
    streaming_initial_seconds: float = Field(
        default=DEFAULT_STREAMING_INITIAL_SECONDS,
        ge=MIN_STREAMING_INITIAL_SECONDS,
        le=MAX_STREAMING_INITIAL_SECONDS,
        description=(
            "Initial audio buffered by streaming routes. Must be a multiple of "
            f"{STREAMING_SECONDS_QUANTUM} seconds. Larger values increase time "
            "to first audio but provide more playback headroom. Omitted: 2.8 s, or, on a server "
            "started with STREAM_CALIBRATION=1, chosen per request from its startup calibration so "
            "playback does not pause on that machine (an explicit value is then logged as a warning)."
        ),
    )
    acoustic_temperature: float | None = Field(default=None, ge=0, le=2)
    acoustic_top_k: int | None = Field(default=None, ge=-1)
    prompt_max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=MAX_VOICE_PROMPT_TOKENS,
        description=(
            "Maximum reference-token count for CB0. Omitted uses the server "
            "default; later codebooks apply their own smaller caps."
        ),
    )
    vibevoice_postprocess: bool | None = Field(
        default=None,
        description=(
            "Enable VibeVoice postprocessing for non-streaming generation. "
            "Streaming always requires and uses VibeVoice."
        ),
    )
    language: str = DEFAULT_LANGUAGE
    tag: Literal["audiobook", "conversational", "agentic"] = DEFAULT_TAG
    use_system_tag: bool = True
    use_verbalization: bool = Field(
        default=False,
        description=(
            f"Legacy form of `verbalizer`: true is {VERBALIZER_CONTEXTUAL!r} on TontaubeV1.1 and "
            f"{VERBALIZER_RULES!r} on Flash, false is {VERBALIZER_OFF!r}. Sent together with `verbalizer` they "
            "must agree (422 otherwise)."
        ),
    )
    verbalizer: str | None = Field(
        default=None,
        description=(
            f"How the text is verbalized: {VERBALIZER_RULES!r} (Flash's rule verbalizer: numbers, dates, times, "
            f"money, units, abbreviations; English), {VERBALIZER_CONTEXTUAL!r} (the model verbalizer, English; the "
            f"server needs ENABLE_VERBALIZATION=1) or {VERBALIZER_OFF!r}. Omitted: {VERBALIZER_OFF!r} on "
            f"TontaubeV1.1, {VERBALIZER_RULES!r} on Flash. Unsupported combinations are refused with 422."
        ),
    )
    trim_silence_padding_ms: int | None = Field(
        default=250,
        ge=0,
        le=2000,
        description=(
            "Trim leading and trailing silence beyond this padding. Defaults "
            "to 250 ms; internal pauses are preserved and null disables trimming."
        ),
    )
    mossformer2_postprocess: bool = Field(
        default=MOSSFORMER2_POSTPROCESS_DEFAULT,
        description=(
            "Cap quiet pauses at 2.5 seconds, then apply hybrid MossFormer2_SR_48K "
            "super-resolution after optional boundary trimming. Enabled by default "
            "for non-streaming requests unless the server sets "
            "MOSSFORMER2_POSTPROCESS_DEFAULT=0 (the default for the lite backend on CPU); "
            "set false to return the original 24 kHz output."
        ),
    )
    include_timestamps: bool = Field(
        default=False,
        description=(
            "Non-streaming /predict, English only: also return `timestamps`, the start and end (seconds "
            "on the returned audio) of each spoken word and letter, from a forced alignment of the text "
            "the model read against its CB0 codes."
        ),
    )
    format: Literal["wav", "mp3", "opus", "pcm16"] = "wav"
    bitrate: Literal["32k", "64k", "96k", "128k"] = Field(
        default="64k",
        description=(
            "Audio bitrate for encoded MP3 or Opus output, including streaming. "
            "`format: \"pcm16\"` (`POST /stream` only: raw 16-bit little-endian mono PCM at 24 kHz, "
            "no codec and so no codec delay; the default of `/stream`) ignores it."
        ),
    )
    priority: Literal["low", "high"] = Field(
        default="low",
        description="Request-level priority gate used consistently by batch and streaming routes.",
    )
    # Lower values receive earlier scheduling within vLLM.
    vllm_priority: int | None = Field(
        default=None,
        description=(
            "Raw vLLM scheduler priority for non-streaming /predict calls only. "
            "Streaming callers should use priority instead."
        ),
    )
    start_mode: Literal["natural", "fast"] | None = Field(
        default=None,
        description=(
            f"Streaming routes with model {STREAM_MODEL_NAME!r} only: how the stream starts, which decides the "
            "time to the first sound. `natural`: the model begins with its own lead silence. `fast`: no lead silence, "
            f"the speech begins about 0.3 seconds earlier in the generated audio; this mode sets the sliders "
            f"{FAST_START_CONTROLS}, which give back the pauses this start loses (the pace can still differ from "
            "`natural` by up to about 10 %, depending on the voice), and a request that sets one of them to another "
            "value (in `controls` or `segment_controls`), sends its sliders as a token string or sets "
            "`use_system_tag` to false is refused with status 422 (`start_mode_conflict`). Omitted = the server's "
            "default "
            "(STREAM_MODEL_START_MODE)."
        ),
    )
    first_segment: Literal["full", "short"] | None = Field(
        default=None,
        description=(
            f"Streaming routes with model {STREAM_MODEL_NAME!r} only, start mode `fast`: the first "
            "text segment, which the model reads in full before its first sound. `full`: the splitter's first piece "
            "(up to 350 characters) with 50 characters of lookahead. `short`: the first piece is cut at a sentence "
            "end, else a comma, semicolon or colon, to STREAM_MODEL_FIRST_SEGMENT_CHARS characters at most, so a "
            "long text starts about as soon as a short one; the pieces after it grow (each at most "
            "STREAM_MODEL_FIRST_SEGMENT_GROWTH times the text before it). `short` with start_mode `natural` is "
            "refused with status 422 (`start_mode_conflict`). Omitted = the server's default "
            "(STREAM_MODEL_FIRST_SEGMENT), which leaves `natural` unchanged."
        ),
    )
    sample_rate: Literal[24000, 48000] | None = Field(
        default=None,
        description=(
            f"Streaming routes (/stream, /ws/stream), model {STREAM_MODEL_NAME!r}: the sample rate of the stream in Hz. "
            "24000 is the model's own. 48000 is the model's audio raised by the optional upsampler (AP-BWE; the server "
            "loads it with STREAM_MODEL_UPSAMPLER=1, else 48000 is refused with status 422, `upsampler_unavailable`). Omitted = the server's default "
            "(STREAM_MODEL_SAMPLE_RATE, 24000). Every audio event, the Opus header and the MP3 stream name the rate they use."
        ),
    )
    quality_guard: bool = Field(
        default=True,
        description=(
            "Streaming routes (/stream, /ws/stream) on the GPU: the CB0-CTC quality guard of this request. `true` (the "
            "default): as the server is configured (CB0_CTC_GUARD, English text, the checkpoint present): an English "
            "segment whose recognised text is too far from the text is generated again, up to the configured number of "
            "retries. `false`: this request skips the guard and its retries (the other serving checks stay). On the "
            "CPU server there is no guard: the field is accepted and has no effect. /predict refuses it with status "
            "422 (`quality_guard_stream_only`)."
        ),
    )
    # Slider controls of a control-enabled CB0 bundle (tontaube/controls.py).
    controls: dict[str, int] | str | None = Field(
        default=None,
        description=(
            "Style sliders: {name: bin}, bin 0 (low end) to bins-1 (high end); a slider left out keeps the "
            "model's choice. GET /controls lists the sliders. A control-token string is accepted too."
        ),
        examples=[{"rate": 1, "pitch_range": 4}],
    )
    segment_controls: list[dict[str, int | None] | str | None] | None = Field(
        default=None,
        description=(
            "Per-segment sliders aligned with a list `text`, merged over `controls` "
            "(a null value drops that control for the segment)."
        ),
    )

    @model_validator(mode="after")
    def segment_controls_aligned(self):
        if self.segment_controls is not None and (
            not isinstance(self.text, list) or len(self.segment_controls) != len(self.text)
        ):
            raise ValueError("segment_controls needs a list text with one entry per segment")
        return self

    @field_validator("language")
    @classmethod
    def canonical_language(cls, value: str) -> str:
        return normalize_language(value)

    @field_validator("streaming_initial_seconds")
    @classmethod
    def aligned_streaming_initial_seconds(cls, value: float) -> float:
        steps = round(value / STREAMING_SECONDS_QUANTUM)
        aligned = steps * STREAMING_SECONDS_QUANTUM
        if not math.isclose(value, aligned, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"streaming_initial_seconds must be a multiple of "
                f"{STREAMING_SECONDS_QUANTUM}"
            )
        return round(aligned, 10)

    @field_validator("voice_path")
    @classmethod
    def safe_server_voice_path(cls, value: str | None) -> str | None:
        if not value:
            return None
        root = Path(
            os.getenv("VOICE_PATH", str(BUNDLED_VOICE_PATH))
        ).expanduser().resolve()
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        candidate = candidate.resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError("voice_path must remain inside VOICE_PATH") from exc
        if candidate.suffix.lower() not in VOICE_AUDIO_EXTENSIONS:
            raise ValueError("voice_path must point to a supported audio file")
        return str(candidate)

    @staticmethod
    def _validate_token_rows(
        rows: list[list[int]] | None,
        max_tokens_per_row: int,
    ) -> list[list[int]] | None:
        if rows is None or not rows:
            return rows
        if len(rows) > 4:
            raise ValueError('token inputs must contain at most four codebook rows')
        for row_index, row in enumerate(rows):
            if len(row) > max_tokens_per_row:
                raise ValueError(
                    f'token row {row_index} must contain at most '
                    f'{max_tokens_per_row} tokens'
                )
            vocab_size = SEMANTIC_VOCAB_SIZE if row_index == 0 else ACOUSTIC_VOCAB_SIZE
            if any(token < 0 or token >= vocab_size for token in row):
                raise ValueError(
                    f'token row {row_index} contains an ID outside [0, {vocab_size})'
                )
        return rows

    @field_validator('voice_tokens', mode='before')
    @classmethod
    def validate_voice_tokens(cls, value):
        if value is None:
            return None
        if not isinstance(value, list) or any(
            not isinstance(row, list) or any(type(token) is not int for token in row)
            for row in value
        ):
            raise ValueError('voice tokens must be lists of integer IDs')
        rows = cls._validate_token_rows(value, MAX_VOICE_PROMPT_TOKENS)
        if not rows or not rows[0]:
            raise ValueError('voice-token rows must not be empty')
        if len({len(row) for row in rows}) > 1:
            raise ValueError('voice-token rows must have equal lengths')
        return rows

    @field_validator('prefix_tokens')
    @classmethod
    def validate_prefix_tokens(cls, value):
        return cls._validate_token_rows(value, MAX_PREFIX_TOKENS_PER_ROW)

    @model_validator(mode="after")
    def one_voice_source(self):
        sources = (
            bool(self.voice_path),
            bool(self.voice_audio_b64),
            bool(self.voice_tokens),
        )
        if sum(sources) > 1:
            raise ValueError(
                'provide only one of voice_path, voice_audio_b64, or voice_tokens'
            )
        if self.voice_latents is not None and not self.voice_tokens:
            raise ValueError('voice_latents go with the voice_tokens of the same voice (/encode_voice)')
        return self

class TTSResponse(BaseModel):
    audio_b64: str
    mime_type: str
    sample_rate: int
    codebook_tokens: list[list[int]] | None = None
    timestamps: dict | None = Field(
        default=None,
        description=(
            "Only with include_timestamps: {text, words: [{text, start, end, char_start, char_end, "
            "confidence}], characters: [{char, index, start, end}]} (tontaube/timestamps.py)."
        ),
    )


class EncodeVoiceRequest(_InstancesRequest):
    voice_audio_b64: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_VOICE_REFERENCE_B64_CHARS,
        validation_alias=AliasChoices("voice_audio_b64", "voice_opus_b64"),
        description=(
            "Base64-encoded voice-reference audio in any FFmpeg-supported format; "
            "only its first 60 seconds are encoded."
        ),
    )
    voice_tokens: list[list[int]] | None = Field(
        default=None,
        description=(
            "Instead of the audio: tokens an earlier /encode_voice returned, best with all "
            f"{DUALCODEC_MAX_CODEBOOKS} rows (`n_codebooks`). They are returned unchanged with their "
            "`voice_latents`, encoded from the tokens decoded to audio (for voices whose audio is gone)."
        ),
    )
    prompt_max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=MAX_VOICE_PROMPT_TOKENS,
        description="Maximum token count to return; omitted returns the full encoded prompt.",
    )
    n_codebooks: int | None = Field(
        default=None,
        ge=1,
        le=DUALCODEC_MAX_CODEBOOKS,
        description=(
            f"Codebook rows to return, up to all {DUALCODEC_MAX_CODEBOOKS} DualCodec levels (for "
            f"decoding back to audio); omitted = the {N_CODEBOOKS} the model uses. Generation "
            f"routes accept at most the first {N_CODEBOOKS} rows."
        ),
    )

    @field_validator("voice_tokens")
    @classmethod
    def _check_voice_tokens(cls, value):
        if value is None:
            return None
        if not 2 <= len(value) <= DUALCODEC_MAX_CODEBOOKS:
            raise ValueError(f"voice_tokens need 2 to {DUALCODEC_MAX_CODEBOOKS} rows (row 0 semantic)")
        if not value[0] or len({len(row) for row in value}) > 1 or len(value[0]) > MAX_VOICE_PROMPT_TOKENS:
            raise ValueError(f"voice-token rows must have equal lengths of 1 to {MAX_VOICE_PROMPT_TOKENS}")
        if any(token < 0 for row in value for token in row):
            raise ValueError("voice tokens must not be negative")
        return value

    @model_validator(mode="after")
    def _one_source(self):
        if bool(self.voice_audio_b64) == bool(self.voice_tokens):
            raise ValueError("provide exactly one of voice_audio_b64 or voice_tokens")
        return self


class EncodeVoiceResponse(BaseModel):
    voice_tokens: list[list[int]] = Field(
        description=(
            "Row 0 semantic, rows 1.. acoustic; its first four rows are the `voice_tokens` "
            "of /predict, /stream and /ws/stream."
        ),
    )
    n_tokens: int
    n_codebooks: int
    duration_seconds: float
    token_rate_hz: float
    model_version: str
    codec: str
    voice_latents: VoiceLatents | None = Field(
        default=None,
        description=(
            f"The voice's latents for {STREAM_MODEL_NAME!r}: send them with `voice_tokens` to /stream or "
            "/ws/stream and that model takes the voice without its audio. Store the object as it is. "
            "null where this server has no VibeVoice."
        ),
    )


class TTSErrorResponse(BaseModel):
    error: str
    code: str | None = Field(
        default=None,
        description="Stable machine-readable reason, where one is defined (e.g. timestamps_unavailable).",
    )


class TTSRequestOptionError(ValueError):
    """A valid request whose selected feature is unavailable. ``code``: optional stable reason for clients."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


class _CodedMessage(str):
    """An error message (compares as the plain string) with a stable machine-readable ``code``."""

    code: str | None = None

    def __new__(cls, message: str, code: str):
        obj = super().__new__(cls, message)
        obj.code = code
        return obj


def _error_body(message: str, code: str | None = None) -> dict:
    """{"error": message} plus "code" when the message carries one."""
    code = code or getattr(message, "code", None)
    return TTSErrorResponse(error=str(message), code=code).model_dump(exclude_none=True)


def _verbalizer_mode(req: TTSRequest, engine) -> str:
    """The verbalization mode of a request (VERBALIZER_RULES, VERBALIZER_CONTEXTUAL or VERBALIZER_OFF) from
    `verbalizer` and the legacy `use_verbalization`; raises TTSRequestOptionError for a contradiction or for a mode
    this server or language cannot do. Defaults: off on TontaubeV1.1, rules on Flash."""
    flash = _flash()
    legacy = req.use_verbalization if "use_verbalization" in req.model_fields_set else None
    legacy_mode = (None if legacy is None else VERBALIZER_OFF if not legacy
                   else VERBALIZER_RULES if flash else VERBALIZER_CONTEXTUAL)
    named = req.verbalizer
    if named is not None and legacy_mode is not None and named != legacy_mode:
        raise TTSRequestOptionError(
            f"verbalizer={named!r} contradicts use_verbalization={str(legacy).lower()}, which means "
            f"{legacy_mode!r} on this server; send one of the two", code="verbalizer_conflict",
        )
    mode = named or legacy_mode or (VERBALIZER_RULES if flash else VERBALIZER_OFF)
    if mode == VERBALIZER_OFF:
        return mode
    asked = named is not None or legacy is True
    label = f"verbalizer={mode!r}" if named is not None else "use_verbalization=true"
    if req.language != "english":
        if not asked:
            return VERBALIZER_OFF     # Flash's default on a request it refuses for its language anyway
        raise TTSRequestOptionError(f"{label} is supported only for English requests")
    if mode == VERBALIZER_CONTEXTUAL and _turbo_cpu():
        raise TTSRequestOptionError(
            f"{label} is not available on the CPU engine (the verbalizer model needs a GPU); use 'rules' or 'off'",
            code="verbalizer_unavailable",
        )
    if mode == VERBALIZER_CONTEXTUAL and (engine is None or getattr(engine, "verbalizer", None) is None):
        raise TTSRequestOptionError(
            f"{label} requires a loaded verbalizer; start the server with ENABLE_VERBALIZATION=1",
            code="verbalizer_unavailable",
        )
    if mode == VERBALIZER_RULES and not flash:
        from tontaube import verbalize_rules

        try:
            verbalize_rules.front_end()
        except Exception as exc:  # noqa: BLE001
            raise TTSRequestOptionError(
                f"{label} is not available on this server: {exc}", code="verbalizer_unavailable",
            ) from exc
    return mode


def _require_verbalizer(req: TTSRequest, engine) -> str:
    """The request's verbalization mode (_verbalizer_mode), checked."""
    return _verbalizer_mode(req, engine)


def _require_timestamps(req: TTSRequest, engine) -> None:
    if not req.include_timestamps:
        return
    if req.language != "english":
        raise TTSRequestOptionError(
            "include_timestamps is only available for English", code="timestamps_unsupported_language",
        )
    if engine is None or getattr(engine, "cb0_ctc", None) is None:
        raise TTSRequestOptionError("timestamps are not available on this server", code="timestamps_unavailable")


# The request fields TontaubeV1.1 Flash reads; it refuses the others (voices, styles, sliders, timestamps, prefixes,
# token and sampling controls of TontaubeV1.1).
FLASH_FIELDS = frozenset({
    "text", "temperature", "seed", "format", "bitrate", "priority", "trim_silence_padding_ms",
    "use_verbalization", "verbalizer", "language",
})


def _flash_option_error(req: TTSRequest) -> str | None:
    # Flash has no MossFormer2 step; an explicit false is accepted for clients that always send the field.
    unsupported = sorted(
        f for f in req.model_fields_set - FLASH_FIELDS
        if not (f == "mossformer2_postprocess" and not req.mossformer2_postprocess)
    )
    if unsupported:
        return f"TontaubeV1.1 Flash does not support {', '.join(unsupported)}"
    if req.language != "english":
        return "TontaubeV1.1 Flash speaks English only"
    return None


def _flash_kwargs(req: TTSRequest) -> dict:
    """FlashEngine.generate / generate_streaming arguments. Flash reads the raw text with its own rule verbalizer
    and chunker (on unless the request sets verbalizer to off or use_verbalization to false), not TontaubeV1.1's text
    preparation."""
    verbalize = _verbalizer_mode(req, None) == VERBALIZER_RULES
    return {"seed": req.seed, "temperature": req.temperature, "verbalize": verbalize, "priority": req.priority}


# TontaubeV1.1 Turbo on the CPU (TTS_MODEL=turbo, LITE_DEVICE=cpu): the request fields its engine reads. The others are
# refused with 422, in three groups: what a later release brings (cloning from audio, per-segment sliders), what the CPU engine
# does not do (timestamps and the base model's sampling and token controls) and, ignored without an error, what only the GPU needs.
TURBO_CPU_FIELDS = frozenset({
    "text", "model", "seed", "format", "bitrate", "priority", "trim_silence_padding_ms", "use_verbalization",
    "verbalizer", "language", "tag", "start_mode", "first_segment", "sample_rate",
    "streaming_initial_seconds", "use_system_tag",     # accepted, no effect on the CPU (its first chunk is the engine's)
    "quality_guard",                                   # accepted, no effect on the CPU (no CTC guard there)
    "controls",                                        # the style sliders: tokens of the header
    "voice_tokens", "voice_latents",                   # a voice as /encode_voice returns it; the tokens alone need encoding: not yet
    "voice_path",                                      # a preset's sample file; read as the preset's name (_turbo_cpu_preset)
})
TURBO_CPU_NOT_YET = frozenset({"voice_audio_b64", "segment_controls"})
TURBO_CPU_NO_EFFECT_FALSE = frozenset({"include_timestamps", "mossformer2_postprocess"})   # an explicit false is accepted
TURBO_CPU_NO_EFFECT_TRUE = frozenset({"vibevoice_postprocess"})                          # an explicit true is accepted


def _turbo_cpu_option_error(req: TTSRequest, stream: bool = False):
    """The coded error for a request field the Turbo CPU engine does not read, else None. stream: a streaming route, where
    include_timestamps keeps the routes' own refusal."""
    given = req.model_fields_set
    unsupported = set(given - TURBO_CPU_FIELDS)
    for name in TURBO_CPU_NO_EFFECT_FALSE:
        if name in unsupported and not getattr(req, name):
            unsupported.discard(name)
    for name in TURBO_CPU_NO_EFFECT_TRUE:
        if name in unsupported and getattr(req, name):
            unsupported.discard(name)
    if stream:
        unsupported.discard("include_timestamps")
    if not unsupported:
        return None
    if "include_timestamps" in unsupported:
        return _CodedMessage("include_timestamps is not supported on the CPU engine (no word timestamps)",
                             "timestamps_unsupported_cpu")
    later = sorted(unsupported & TURBO_CPU_NOT_YET)
    if later:
        return _CodedMessage(
            f"{', '.join(later)} not available on the CPU engine yet: a voice goes in as a preset (voice_path of its sample file) "
            "or as voice_tokens with its voice_latents (from /encode_voice on a GPU server or the client), the sliders as "
            "`controls` for the whole request; cloning from audio and per-segment sliders come in a later release", "cpu_not_yet")
    return _CodedMessage(f"TontaubeV1.1 Turbo on the CPU does not support {', '.join(sorted(unsupported))}", "cpu_unsupported_field")


def _stream_sample_rate(req: TTSRequest, engine) -> int:
    """The sample rate of a stream: the request's `sample_rate`, else STREAM_MODEL_SAMPLE_RATE for the streaming model, else
    the engine's own. 48000 needs the upsampler (tontaube/upsample.py, STREAM_MODEL_UPSAMPLER=1): refused (422) where it is not loaded."""
    from tontaube import upsample

    native = getattr(engine, "sample_rate", DUALCODEC_SAMPLE_RATE)
    rate = req.sample_rate or (STREAM_MODEL_SAMPLE_RATE if req.model == STREAM_MODEL_NAME else native)
    if rate == native:
        return rate
    if req.model != STREAM_MODEL_NAME and not _flash():
        raise TTSRequestOptionError(f"sample_rate {rate} is for model {STREAM_MODEL_NAME!r}; this model streams at {native} Hz",
                                    code="sample_rate_unsupported")
    if rate == upsample.UPSAMPLED_RATE and native == upsample.NATIVE_RATE:
        if upsample.available(engine):      # the engine hands out 48 kHz pieces (generate_streaming(sample_rate=48000))
            return rate
        raise TTSRequestOptionError(upsample.unavailable_message(), code="upsampler_unavailable")
    raise TTSRequestOptionError(f"sample_rate {rate} is not available: this server streams at {native} Hz",
                                code="sample_rate_unsupported")


def _turbo_cpu_preset(voice_path: str, engine) -> str:
    """The CPU engine's preset name for `voice_path`, a sample file of VOICE_PATH: the GPU identifies a preset by its sample file,
    the CPU by the file's stem (the name in the engine's voices, any case). Any other path is a 422 (voice_path_not_preset_cpu)."""
    from tontaube.voice_catalog import available_voice_files

    root = Path(os.getenv("VOICE_PATH", str(BUNDLED_VOICE_PATH))).expanduser().resolve()
    path = Path(voice_path)
    presets = {name.casefold(): name for name in engine.preset_voices()}
    if any(path == sample for sample, _ in available_voice_files(root)) and path.stem.casefold() in presets:
        return presets[path.stem.casefold()]
    raise TTSRequestOptionError(
        f"voice_path {path.name!r} is not a preset voice of the CPU server; it serves its preset voices "
        f"({', '.join(sorted(presets.values()))}) as the voice_path of their sample files, and voice_tokens with voice_latents",
        code="voice_path_not_preset_cpu")


def _turbo_cpu_inputs(req: TTSRequest, engine) -> tuple:
    """(text, generate / generate_streaming keyword arguments) of a request on the Turbo CPU engine. The engine reads the raw
    text (its own sanitizer and splitter, as the server's); here only the end punctuation and, for verbalizer "rules",
    Flash's rule verbalizer. A text in segments goes in as one text, one segment per line."""
    from tontaube.config import _stream_model_first_segment, _stream_model_start_mode

    mode = _verbalizer_mode(req, engine)
    text = _prepare_raw_text(req.text)
    if req.voice_tokens and req.voice_latents is None:
        raise TTSRequestOptionError("voice_tokens need their voice_latents on the CPU engine (it cannot encode a voice yet): "
                                    "send both as /encode_voice returns them", code="cpu_not_yet")
    if mode == VERBALIZER_RULES:
        from tontaube import verbalize_rules

        text = [verbalize_rules.verbalize(segment) for segment in text] if isinstance(text, list) else verbalize_rules.verbalize(text)
    start_mode = req.start_mode or _stream_model_start_mode()
    if req.first_segment == "short" and start_mode != "fast":
        raise TTSRequestOptionError(
            "first_segment 'short' needs start_mode 'fast'", code="start_mode_conflict")
    first_segment = req.first_segment or (_stream_model_first_segment() if start_mode == "fast" else "full")
    voice = None
    if req.voice_path:                  # a preset: the engine reads its name
        voice = _turbo_cpu_preset(req.voice_path, engine)
    if req.voice_tokens:                # voice_tokens + voice_latents: the voice as the GPU path reads it (codes and latents cut to whole units)
        from tontaube.voice_latents import given_voice

        try:
            codes, latents = given_voice(req.voice_tokens, req.voice_latents.array(), float(os.getenv("STREAM_MODEL_PROMPT_SECONDS") or 10.0))
        except VoicePromptError as exc:
            raise TTSRequestOptionError(str(exc), code="voice_unusable") from exc
        voice = {"tokens": codes, "latents": latents}
    controls = req.controls
    if controls and start_mode == "fast":     # the fast start sets its own slider(s) on top, as on the GPU
        from tontaube.controls import fixed_controls

        try:
            controls = fixed_controls(controls, None, FAST_START_CONTROLS, 'start_mode "fast"')
        except ValueError as exc:
            raise TTSRequestOptionError(str(exc), code="start_mode_conflict") from exc
    return text, {"seed": req.seed, "language": req.language, "tag": req.tag, "start_mode": start_mode,
                  "first_segment": first_segment, "voice": voice, "priority": req.priority,
                  **({"controls": controls} if controls else {})}


def _scaled_chars(limit: int, scale: float) -> int:
    return max(1, round(limit * scale))


def _split_with_controls(
    text, segment_controls, digit_weight: int = 1, chunk_scales: list[float] | None = None,
):
    """split_long_text keeping segment_controls aligned: pieces inherit their segment's entry.

    Then pieces under 50 chars join a neighbour (merge_short_pieces):
    pieces split from the same text with MERGE_SHORT_PIECES; across client segments whose
    segment_controls entries are identical with MERGE_SHORT_CLIENT_SEGMENTS (both opt-in).
    ``chunk_scales`` (one per segment, TTSEngine.chunk_char_scales) scale each segment's split
    length and merge limit. NO_SHORT_FINAL_SENTENCE (on by default) keeps the splitter and the
    merge from ending a piece on a 1-2-word sentence (tontaube/text.py).
    """
    scales = chunk_scales or [1.0] * (1 if isinstance(text, str) else len(text))
    if isinstance(text, str):
        pieces = split_long_text(
            text, max_chars=_scaled_chars(MAX_TEXT_CHARS_PER_CHUNK, scales[0]),
            digit_weight=digit_weight, avoid_short_final=NO_SHORT_FINAL_SENTENCE,
        )
        if isinstance(pieces, str) or not (MERGE_SHORT_PIECES or MERGE_SHORT_CLIENT_SEGMENTS):
            return pieces, None
        pieces, _ = merge_short_pieces(
            pieces, max_chars=_scaled_chars(MAX_MERGED_PIECE_CHARS, scales[0]),
            digit_weight=digit_weight, avoid_short_final=NO_SHORT_FINAL_SENTENCE,
        )
        return (pieces[0] if len(pieces) == 1 else pieces), None
    entries = segment_controls if segment_controls is not None else [None] * len(text)
    pieces, controls, origins, limits = [], [], [], []
    for index, (segment, value, scale) in enumerate(zip(text, entries, scales)):
        split = split_long_text(
            [segment], max_chars=_scaled_chars(MAX_TEXT_CHARS_PER_CHUNK, scale),
            digit_weight=digit_weight, avoid_short_final=NO_SHORT_FINAL_SENTENCE,
        )
        pieces.extend(split)
        controls.extend([value] * len(split))
        origins.extend([index] * len(split))
        limits.extend([_scaled_chars(MAX_MERGED_PIECE_CHARS, scale)] * len(split))
    if MERGE_SHORT_CLIENT_SEGMENTS:
        # Neighbours with identical controls entries, within a segment and across segments.
        pieces, controls = merge_short_pieces(
            pieces, controls, max_chars=limits, digit_weight=digit_weight, avoid_short_final=NO_SHORT_FINAL_SENTENCE,
        )
    elif MERGE_SHORT_PIECES:
        pieces, origins = merge_short_pieces(
            pieces, origins, max_chars=limits, digit_weight=digit_weight, avoid_short_final=NO_SHORT_FINAL_SENTENCE,
        )
        controls = [entries[index] for index in origins]
    return pieces, (controls if segment_controls is not None else None)


def _chunk_scales(req: TTSRequest, engine, text, segment_controls) -> list[float] | None:
    """Per-segment chunk-length scales from the rate slider (CB0_RATE_AWARE_CHUNK_CHARS)."""
    if req.controls is None and segment_controls is None:
        return None
    return engine.chunk_char_scales(
        len(text) if isinstance(text, list) else 1, req.language, req.tag, req.use_system_tag,
        controls=req.controls, segment_controls=segment_controls,
    )


def _require_controls(req: TTSRequest, engine, text, segment_controls) -> None:
    if req.controls is None and segment_controls is None:
        return
    n_segments = len(text) if isinstance(text, list) else 1
    try:
        engine._cb0_system_tags(
            "", n_segments, req.language, req.tag, req.use_system_tag,
            controls=req.controls, segment_controls=segment_controls,
        )
    except ValueError as exc:
        raise TTSRequestOptionError(str(exc)) from exc


def _require_vibevoice(req: TTSRequest, engine) -> None:
    if req.vibevoice_postprocess is True and engine.vv_tokenizer is None:
        raise TTSRequestOptionError(
            "vibevoice_postprocess=true requires VibeVoice; start the server "
            "with ENABLE_VIBEVOICE=1"
        )


def _streaming_option_error(req: TTSRequest, transport: Literal["mp3", "opus", "pcm16"]) -> str | None:
    """Return a clear error for request fields unsupported by a stream transport."""
    if req.vibevoice_postprocess is False:
        return "streaming requires vibevoice_postprocess=true"
    if (
        req.mossformer2_postprocess
        and "mossformer2_postprocess" in req.model_fields_set
    ):
        return "mossformer2_postprocess is supported only by non-streaming /predict"
    if req.include_timestamps:
        return _CodedMessage(
            "include_timestamps is supported only by non-streaming /predict", "timestamps_not_streamable",
        )
    if "format" in req.model_fields_set and req.format != transport:
        return f"this streaming route outputs {transport}; set format={transport!r} or omit format"
    if req.vllm_priority is not None:
        return "vllm_priority is not supported for streaming; use priority='low' or 'high'"
    if req.start_mode is not None and req.model != STREAM_MODEL_NAME:
        return _CodedMessage(f"start_mode needs model {STREAM_MODEL_NAME!r}", "start_mode_unsupported")
    if req.first_segment is not None and req.model != STREAM_MODEL_NAME:
        return _CodedMessage(f"first_segment needs model {STREAM_MODEL_NAME!r}", "first_segment_unsupported")
    if req.model == STREAM_MODEL_NAME:
        if req.voice_tokens and req.voice_latents is None:
            return _CodedMessage(
                f"model {STREAM_MODEL_NAME} needs the voice reference as audio (voice_audio_b64 or voice_path) or "
                "voice_tokens with their voice_latents (/encode_voice)",
                "model_voice_tokens_unsupported",
            )
        if req.prefix_text or req.prefix_tokens:
            return _CodedMessage(
                f"model {STREAM_MODEL_NAME} does not support prefix_text / prefix_tokens", "model_prefix_unsupported",
            )
        return None   # its first chunk has no token budget to check
    required_tokens = (
        round(req.streaming_initial_seconds * DUALCODEC_HZ)
        + STREAMING_DC_PAD_TOKENS
    )
    if req.max_new_tokens is not None and req.max_new_tokens < required_tokens:
        return (
            f"max_new_tokens must be at least {required_tokens} when "
            f"streaming_initial_seconds={req.streaming_initial_seconds:g}"
        )
    return None


def _default_model_unloaded(engine) -> str | None:
    """The coded error for a request to the default model on a server that serves only the streaming model
    (STREAM_MODEL_ONLY), else None."""
    serves = getattr(engine, "serves_default_model", None)
    if callable(serves) and serves() is False:
        return _CodedMessage(
            f"model {MODEL_VERSION} is not loaded on this server (STREAM_MODEL_ONLY=1); use model "
            f"{STREAM_MODEL_NAME!r}", "model_not_loaded",
        )
    return None


def _model_error(req: TTSRequest, engine) -> str | None:
    """A clear error when the request names a model this server did not load."""
    if req.model != STREAM_MODEL_NAME:
        return _default_model_unloaded(engine)
    if _turbo_cpu():
        return None         # the CPU engine's one model; its start modes and first segments are checked with the fields
    if req.model == STREAM_MODEL_NAME and getattr(engine, "stream_model", None) is None:
        return _CodedMessage(
            f"model {STREAM_MODEL_NAME} is not loaded on this server (STREAM_MODEL_PATH)", "model_not_loaded",
        )
    if req.model == STREAM_MODEL_NAME:
        config = getattr(engine, "config", None)
        if (req.start_mode or getattr(config, "stream_model_start_mode", None)) == "fast":
            from tontaube.direct.stream import fast_start_controls, fast_start_unavailable

            missing = fast_start_unavailable(engine)
            if missing and req.start_mode is None:
                # the server default cannot start fast here (e.g. no pause slider): every later request starts natural
                logger.warning('Default start_mode "fast" is not available on this server (%s): using "natural"', missing)
                config.stream_model_start_mode = "natural"
            elif missing:
                return _CodedMessage(
                    f'start_mode "fast" is not available on this server: {missing}', "start_mode_unsupported",
                )
            else:
                try:
                    fast_start_controls(engine, req.controls, req.segment_controls, req.use_system_tag)
                except ValueError as exc:
                    return _CodedMessage(str(exc), "start_mode_conflict")
        if req.first_segment == "short":
            from tontaube.direct.stream import first_segment_choice

            try:
                first_segment_choice(config, req.first_segment,
                                     req.start_mode or getattr(config, "stream_model_start_mode", None))
            except ValueError as exc:
                return _CodedMessage(str(exc), "start_mode_conflict")
    return None


def _bitrate_number(value: str, *, bits_per_second: bool) -> int:
    kbps = int(value.removesuffix("k"))
    return kbps * 1000 if bits_per_second else kbps


def _continuation_context(req: TTSRequest, engine) -> str | None:
    """prefix_text, when the first segment's verbalization reads it as context (VERBALIZE_PREFIX_CONTEXT)."""
    if req.prefix_text and req.prefix_text.strip() and engine.config.verbalize_prefix_context:
        return req.prefix_text
    return None


async def _verbalize_segment(engine, segment: str, context: str | None) -> str:
    if context:
        return await engine.verbalizer.verbalize_continuation(context, segment)
    return await engine.verbalizer.verbalize(segment)


async def synthesize(req: TTSRequest) -> dict:
    if req.priority == "high":
        async with get_gate().high():
            return await _synthesize(req)
    return await _synthesize(req)


async def _synthesize_flash(req: TTSRequest, engine) -> dict:
    """/predict with TontaubeV1.1 Flash: edge trim and encoding as for TontaubeV1.1, on the audio as the engine makes
    it."""
    error = _flash_option_error(req)
    if error:
        raise TTSRequestOptionError(error)
    audio = await engine.generate(text=req.text, **_flash_kwargs(req))
    if not len(audio):
        raise TTSRequestOptionError("text contains nothing to speak")
    sample_rate = engine.sample_rate
    if req.trim_silence_padding_ms is not None:
        audio = _trim_boundary_silence(audio, padding_ms=req.trim_silence_padding_ms, sample_rate=sample_rate)
    audio_bytes, mime_type = _encode_audio(audio, req.format, req.bitrate, sample_rate=sample_rate)
    return TTSResponse(
        audio_b64=base64.b64encode(audio_bytes).decode("ascii"),
        mime_type=mime_type,
        sample_rate=sample_rate,
    ).model_dump()


async def _synthesize_turbo_cpu(req: TTSRequest) -> dict:
    """/predict with TontaubeV1.1 Turbo on the CPU: the stream collected, then edge trim and encoding as for TontaubeV1.1."""
    engine = await _get_engine()
    req = _default_stream_model(req, engine)        # no `model` named: the one model this server has
    error = _turbo_cpu_option_error(req) or _model_error(req, engine)
    if error:
        raise TTSRequestOptionError(str(error), code=getattr(error, "code", None))
    text, kwargs = _turbo_cpu_inputs(req, engine)
    audio = await engine.generate(text, **kwargs)
    if not len(audio):
        raise TTSRequestOptionError("text contains nothing to speak")
    sample_rate = engine.sample_rate
    if req.trim_silence_padding_ms is not None:
        audio = _trim_boundary_silence(audio, padding_ms=req.trim_silence_padding_ms, sample_rate=sample_rate)
    audio_bytes, mime_type = _encode_audio(audio, req.format, req.bitrate, sample_rate=sample_rate)
    return TTSResponse(
        audio_b64=base64.b64encode(audio_bytes).decode("ascii"),
        mime_type=mime_type,
        sample_rate=sample_rate,
    ).model_dump()


async def _synthesize(req: TTSRequest) -> dict:
    if _turbo_cpu():
        return await _synthesize_turbo_cpu(req)
    if req.model == STREAM_MODEL_NAME:      # a server that loads Turbo answers it in the /predict route itself
        raise TTSRequestOptionError(
            f"model {STREAM_MODEL_NAME} is not loaded on this server (STREAM_MODEL_PATH)", code="model_not_loaded",
        )
    if req.start_mode is not None:
        raise TTSRequestOptionError(f"start_mode needs model {STREAM_MODEL_NAME!r}", code="start_mode_unsupported")
    if req.first_segment is not None:
        raise TTSRequestOptionError(f"first_segment needs model {STREAM_MODEL_NAME!r}", code="first_segment_unsupported")
    engine = await _get_engine()
    if _flash():
        return await _synthesize_flash(req, engine)
    unloaded = _default_model_unloaded(engine)
    if unloaded:
        raise TTSRequestOptionError(str(unloaded), code=unloaded.code)
    mode = _require_verbalizer(req, engine)
    _require_vibevoice(req, engine)
    _require_timestamps(req, engine)
    raw = _prepare_raw_text(req.text)
    segment_controls = req.segment_controls
    if mode == VERBALIZER_RULES:
        from tontaube import verbalize_rules

        raw = [verbalize_rules.verbalize(segment) for segment in raw] if isinstance(raw, list) \
            else verbalize_rules.verbalize(raw)
    elif mode == VERBALIZER_CONTEXTUAL:
        context = _continuation_context(req, engine)   # only the first segment continues the prefix
        if isinstance(raw, str) and context is None:
            # One text without a prefix: the verbalizer reads it whole and cuts it at paragraphs itself,
            # so tables, headings and lists keep their context. The spoken text is split below.
            raw, segment_controls = await engine.verbalizer.verbalize(raw), None
        else:
            raw, segment_controls = _split_with_controls(
                raw, segment_controls, digit_weight=4,
                chunk_scales=_chunk_scales(req, engine, raw, segment_controls),
            )
            if isinstance(raw, list):
                raw = [
                    await _verbalize_segment(engine, segment, context if index == 0 else None)
                    for index, segment in enumerate(raw)
                ]
            else:
                raw = await _verbalize_segment(engine, raw, context)
    text = (
        [sanitize_text_for_tts(segment) for segment in raw]
        if isinstance(raw, list)
        else sanitize_text_for_tts(raw)
    )
    text, segment_controls = _split_with_controls(
        text, segment_controls,
        chunk_scales=_chunk_scales(req, engine, text, segment_controls),
    )
    _require_controls(req, engine, text, segment_controls)

    generated = await engine.generate(
        text=text,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        frequency_penalty=req.frequency_penalty,
        silence_logit_bias=req.silence_logit_bias,
        seed=req.seed,
        voice_path=req.voice_path,
        voice_audio_b64=req.voice_audio_b64,
        voice_tokens=req.voice_tokens,
        prefix_text=req.prefix_text or None,
        prefix_tokens=req.prefix_tokens,
        max_new_tokens=req.max_new_tokens,
        vibevoice_postprocess=req.vibevoice_postprocess,
        acoustic_temperature=req.acoustic_temperature,
        acoustic_top_k=req.acoustic_top_k,
        prompt_max_tokens=req.prompt_max_tokens,
        language=req.language,
        tag=req.tag,
        use_system_tag=req.use_system_tag,
        vllm_priority=req.vllm_priority,
        controls=req.controls,
        segment_controls=segment_controls,
        **({"return_piece_frames": True} if req.include_timestamps else {}),
    )
    audio, codebook_tokens = generated[0], generated[1]
    alignments = timeline = None
    if req.include_timestamps:
        # include_timestamps: align each piece on its own CB0 codes now; the times are on the decoded audio and
        # `timeline` carries them through the edge trim and the pause cap below (tontaube/timestamps.py).
        from tontaube import timestamps as ts

        pieces = [text] if isinstance(text, str) else list(text)
        alignments = await asyncio.to_thread(
            ts.align_pieces_safe, engine.cb0_ctc, codebook_tokens[0], generated[2], pieces,
        )
        timeline = ts.Timeline()

    output_sample_rate = DUALCODEC_SAMPLE_RATE
    # engine.generate scaled the audio by
    # -OUTPUT_HEADROOM_DB dB. The edge trim and the pause cap lower their fixed
    # thresholds by the same dB, so their cut points match the unscaled audio
    # and the headroom is a pure level change (0 dB: the old thresholds).
    headroom_db = engine.config.output_headroom_db
    if req.trim_silence_padding_ms is not None:
        bounds = _trim_bounds(
            audio,
            padding_ms=req.trim_silence_padding_ms,
            headroom_db=headroom_db,
            # PREFIX_LEAD_TRIM_PADDING_MS: a shorter LEADING edge for a continuation (prefixed request); the tail keeps the request's
            lead_padding_ms=engine.config.prefix_lead_trim_padding_ms if req.prefix_text else None,
        )
        if bounds is not None:
            audio = audio[..., bounds[0]:bounds[1]]
            if timeline is not None:
                timeline.trim(bounds[0], bounds[1], output_sample_rate)
    if req.mossformer2_postprocess:
        pause_cuts = [] if timeline is not None else None
        cap_rate = output_sample_rate
        audio, output_sample_rate = await asyncio.to_thread(
            _apply_mossformer2_postprocessing,
            audio,
            output_sample_rate,
            headroom_db=headroom_db,
            **({"cuts_out": pause_cuts} if pause_cuts is not None else {}),
        )
        if timeline is not None:
            timeline.cut(pause_cuts, cap_rate)  # the cuts the cap applied, in samples at its input rate
    if req.prefix_text and engine.config.prefix_start_fade:
        # PREFIX_START_FADE: the client splices this continuation after its own audio; fade the
        # response's first prefix_start_fade_ms in, on the final audio (after trim / pause cap / MossFormer2).
        from tontaube.dualcodec_utils import start_fade

        audio = start_fade(audio, engine.config.prefix_start_fade_ms, output_sample_rate)
    timestamps = None
    if timeline is not None:
        from tontaube import timestamps as ts

        timeline.finish(audio.shape[-1] / output_sample_rate)
        timestamps = ts.assemble(alignments, timeline)
    audio_bytes, mime_type = _encode_audio(
        audio,
        req.format,
        req.bitrate,
        sample_rate=output_sample_rate,
    )
    return TTSResponse(
        audio_b64=base64.b64encode(audio_bytes).decode("ascii"),
        mime_type=mime_type,
        sample_rate=output_sample_rate,
        codebook_tokens=codebook_tokens,
        timestamps=timestamps,
    ).model_dump()


# --- OpenAI-compatible speech route (/v1/audio/speech) ---
OPENAI_MEDIA_TYPES = {
    "mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac", "wav": "audio/wav",
    "pcm": "audio/pcm",
}
OPENAI_PCM_RATE = 24000


class OpenAISpeechRequest(BaseModel):
    """The body of OpenAI's POST /v1/audio/speech."""

    model: str | None = Field(
        default=None,
        description="A Tontaube model name, or any other name (OpenAI's tts-1, tts-1-hd, gpt-4o-mini-tts, ...) or none for "
                    "the model this server serves.",
    )
    input: str
    voice: str | None = None
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float | None = None
    instructions: str | None = None
    stream_format: str | None = None
    verbalizer: str | None = Field(
        default=None,
        description=f"Tontaube extension: {', '.join(VERBALIZER_MODES)} (see POST /predict); the model's default if omitted.",
    )

    @field_validator("verbalizer")
    @classmethod
    def known_verbalizer(cls, value: str | None) -> str | None:
        return _verbalizer_name(value)

    @field_validator("input")
    @classmethod
    def input_like_predict(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("input must not be empty")
        if len(value) > MAX_REQUEST_TEXT_CHARS:
            raise ValueError(f"input must contain at most {MAX_REQUEST_TEXT_CHARS} characters")
        return value


def _openai_error_body(message: str, status_code: int = 400) -> dict:
    kind = "invalid_request_error" if status_code < 500 else "server_error"
    return {"error": {"message": str(message), "type": kind, "code": None}}


def _validation_message(exc: Exception) -> str:
    errors = getattr(exc, "errors", None)
    if errors is None:
        return "request body must be JSON"
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'body'}: {error['msg'].removeprefix('Value error, ')}"
        for error in errors()
    )


def _openai_voice_path(voice: str | None) -> str | None:
    """The VOICE_PATH voice named `voice` (case-insensitive), or None for the default voice."""
    if not voice:
        return None
    from tontaube.voice_catalog import available_voice_files

    root = Path(os.getenv("VOICE_PATH", str(BUNDLED_VOICE_PATH))).expanduser().resolve()
    wanted = voice.strip().casefold()
    return next((str(path) for path, _ in available_voice_files(root) if path.stem.casefold() == wanted), None)


def _ffmpeg_found() -> bool:
    import shutil

    return shutil.which(AudioSegment.converter) is not None


def _float_samples(audio) -> np.ndarray:
    if isinstance(audio, np.ndarray):
        return audio.reshape(-1).astype(np.float32, copy=False)
    return audio.squeeze().cpu().float().numpy().reshape(-1)


class _OpusFramedWriter:
    """/stream with format "opus": the framed Opus of /ws/stream (tontaube/opus_stream.py OpusStreamEncoder: a frame count
    and each 20 ms frame with its length, little-endian uint16) in each event's `audio_b64`."""

    def __init__(self, sample_rate: int, bitrate: int):
        from tontaube.opus_stream import OpusStreamEncoder

        self._encoder = OpusStreamEncoder(sample_rate, bitrate=bitrate)

    def write_chunk(self, audio) -> bytes:
        return self._encoder.encode(audio)

    def close(self) -> bytes:
        return self._encoder.flush()


STREAM_FORMATS = ("pcm16", "mp3", "opus")


def _default_stream_model(req: TTSRequest, engine) -> TTSRequest:
    """/stream and /ws/stream: a request that names no `model` gets Turbo when this server loads it and the base
    model otherwise (Flash: its own model, no change). The base model stays selectable with "model": "TontaubeV1.1".
    A request with a prefix, or voice_tokens without their voice_latents (Turbo takes neither), keeps the base model
    while the server serves it."""
    if "model" in req.model_fields_set or _flash() or getattr(engine, "stream_model", None) is None:
        return req
    serves_base = getattr(engine, "serves_default_model", lambda: True)()
    if serves_base and ((req.voice_tokens and req.voice_latents is None) or req.prefix_text or req.prefix_tokens):
        return req
    return req.model_copy(update={"model": STREAM_MODEL_NAME})


def _predict_selects_stream_model(req: TTSRequest, engine) -> bool:
    """/predict on a GPU server that loads Turbo: whether the request goes to Turbo (named, or no `model` on a server that
    serves Turbo alone, `--model turbo`). Its stream is then collected into the one response."""
    if _flash() or _turbo_cpu() or getattr(engine, "stream_model", None) is None:
        return False
    if req.model == STREAM_MODEL_NAME:
        return True
    return "model" not in req.model_fields_set and getattr(engine, "serves_default_model", lambda: True)() is False


def _stream_model_predict_error(req: TTSRequest):
    """/predict with Turbo on the GPU: the coded error for a field its collected stream cannot honour, else None."""
    if req.include_timestamps:
        return _CodedMessage(f"include_timestamps is not available with model {STREAM_MODEL_NAME} (no word timestamps)",
                             "timestamps_unsupported_turbo")
    unsupported = [name for name, given in (
        ("mossformer2_postprocess", req.mossformer2_postprocess and "mossformer2_postprocess" in req.model_fields_set),
        ("vibevoice_postprocess=false", req.vibevoice_postprocess is False),
        ("vllm_priority", req.vllm_priority is not None),
    ) if given]
    if unsupported:
        return _CodedMessage(f"model {STREAM_MODEL_NAME} does not support {', '.join(unsupported)}", "turbo_unsupported_field")
    if req.voice_tokens and req.voice_latents is None:
        return _CodedMessage(
            f"model {STREAM_MODEL_NAME} needs the voice reference as audio (voice_audio_b64 or voice_path) or "
            "voice_tokens with their voice_latents (/encode_voice)", "model_voice_tokens_unsupported")
    if req.prefix_text or req.prefix_tokens:
        return _CodedMessage(f"model {STREAM_MODEL_NAME} does not support prefix_text / prefix_tokens", "model_prefix_unsupported")
    return None


def _openai_model(name: str | None, engine) -> str:
    """/v1/audio/speech: the model a request's `model` selects. A Tontaube model name selects that model (one this server
    did not load is refused by _model_error); OpenAI's names (tts-1, tts-1-hd, gpt-4o-mini-tts, ...), any other name and
    none select the model this server serves: Turbo where it is the only one (`--model turbo`, GPU or CPU), else
    TontaubeV1.1."""
    name = canonical_model_name(name) if name else None
    if name in (MODEL_VERSION, STREAM_MODEL_NAME):
        return name
    if _turbo_cpu() or getattr(engine, "serves_default_model", lambda: True)() is False:
        return STREAM_MODEL_NAME
    return MODEL_VERSION


def _stream_format(req: TTSRequest) -> str:
    """The output format of /stream: pcm16 unless the request names one (mp3, opus; `wav` is not a stream format)."""
    return req.format if "format" in req.model_fields_set else "pcm16"


class _PcmWriter:
    """16-bit little-endian mono PCM at `rate`: the engine's own (/stream, a plain copy) or OpenAI's 24 kHz, for
    which a 48 kHz engine's audio goes through a Kaiser-windowed sinc low-pass (11 kHz, about 86 dB stopband from
    12 kHz) and keeps every second sample."""

    def __init__(self, sample_rate: int, rate: int = OPENAI_PCM_RATE):
        from tontaube.stream_writers import pcm16

        if sample_rate % rate:
            raise ValueError(f"cannot make {rate} Hz pcm from {sample_rate} Hz")
        self._pcm16, self._step, self._in, self._out = pcm16, sample_rate // rate, 0, 0
        n = 80 * self._step + 1
        t = np.arange(n) - n // 2
        cutoff = 11000 / sample_rate
        taps = 2 * cutoff * np.sinc(2 * cutoff * t) * np.kaiser(n, 8.6)
        self._taps = taps / taps.sum()
        self._buf = np.zeros(n // 2)        # output k is centred on input sample k * step

    def _decimate(self, samples: np.ndarray) -> np.ndarray:
        if self._step == 1:
            return samples
        self._buf = np.concatenate([self._buf, samples])
        n = len(self._taps)
        count = (len(self._buf) - n) // self._step + 1 if len(self._buf) >= n else 0
        if count == 0:
            return np.zeros(0)
        out = sliding_window_view(self._buf, n)[: count * self._step: self._step] @ self._taps
        self._buf = self._buf[count * self._step:]
        return out

    def write_chunk(self, audio) -> bytes:
        samples = _float_samples(audio)
        self._in += len(samples)
        out = self._decimate(samples)
        self._out += len(out)
        return self._pcm16(out).astype("<i2").tobytes()

    def close(self) -> bytes:
        if self._step == 1:
            return b""
        out = self._decimate(np.zeros(len(self._taps)))[: -(-self._in // self._step) - self._out]
        self._out += len(out)
        return self._pcm16(out).astype("<i2").tobytes()


def _ogg_crc_table() -> list[int]:
    table = []
    for byte in range(256):
        crc = byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7 if crc & 0x80000000 else crc << 1) & 0xFFFFFFFF
        table.append(crc)
    return table


_OGG_CRC = _ogg_crc_table()


class _OggOpusWriter:
    """Ogg Opus (RFC 7845), streamable: 20 ms Opus packets, one or more pages per chunk. The last page's granule
    position ends the stream on the last real sample."""

    def __init__(self, sample_rate: int, bitrate: int):
        import struct

        import opuslib

        from tontaube.stream_writers import pcm16

        self._struct, self._pcm16 = struct, pcm16
        self._encoder = opuslib.Encoder(sample_rate, 1, opuslib.APPLICATION_AUDIO)
        self._encoder.bitrate = bitrate
        self._frame, self._scale = sample_rate // 50, 48000 // sample_rate
        self._lookahead = self._encoder.lookahead
        self._rest = np.zeros(0, np.int16)
        self._serial, self._seq, self._granule, self._samples, self._encoded = secrets.randbits(32), 0, 0, 0, 0
        head = b"OpusHead" + struct.pack("<BBHIhB", 1, 1, self._lookahead * self._scale, sample_rate, 0, 0)
        vendor = b"Tontaube"
        tags = b"OpusTags" + struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", 0)
        self._header = self._page([head], 0, 0x02) + self._page([tags], 0, 0)

    def _page(self, packets: list[bytes], granule: int, flags: int) -> bytes:
        lacing = b"".join(bytes([255] * (len(p) // 255) + [len(p) % 255]) for p in packets)
        page = bytearray(self._struct.pack("<4sBBqIIIB", b"OggS", 0, flags, granule, self._serial, self._seq, 0,
                                           len(lacing)) + lacing + b"".join(packets))
        self._seq += 1
        crc = 0
        for byte in page:
            crc = ((crc << 8) & 0xFFFFFFFF) ^ _OGG_CRC[(crc >> 24) ^ byte]
        page[22:26] = self._struct.pack("<I", crc)
        return bytes(page)

    def _pages(self, pcm: np.ndarray, last: bool = False) -> bytes:
        header, self._header = self._header, b""
        fs = self._frame
        packets = [self._encoder.encode(pcm[i:i + fs].tobytes(), fs) for i in range(0, len(pcm) - fs + 1, fs)]
        self._encoded += len(packets) * fs
        pages, group, segments = [header], [], 0
        for index, packet in enumerate(packets):
            group.append(packet)
            segments += len(packet) // 255 + 1
            self._granule += fs * self._scale
            final = last and index == len(packets) - 1
            if final or index == len(packets) - 1 or segments > 200:
                granule = (self._lookahead + self._samples) * self._scale if final else self._granule
                pages.append(self._page(group, granule, 0x04 if final else 0))
                group, segments = [], 0
        return b"".join(pages)

    def write_chunk(self, audio) -> bytes:
        pcm = self._pcm16(audio)
        self._samples += len(pcm)
        pcm = np.concatenate([self._rest, pcm])
        whole = len(pcm) // self._frame * self._frame
        self._rest = pcm[whole:]
        return self._pages(pcm[:whole])

    def close(self) -> bytes:
        """The rest, zero-padded past the encoder's lookahead so that every real sample is decoded."""
        needed = self._samples + self._lookahead - self._encoded
        pcm = np.zeros(-(-needed // self._frame) * self._frame, np.int16)
        pcm[:len(self._rest)] = self._rest
        return self._pages(pcm, last=True)


def create_app():
    import asyncio as _asyncio

    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse
    from fastapi import status
    from tontaube.config import CORS_ALLOWED_ORIGINS, REQUIRE_API_KEY, TTS_API_KEY
    from tontaube.stream_writers import Mp3StreamWriter, PcmStreamWriter

    _enable_streaming = os.getenv("ENABLE_STREAMING", "1") == "1"
    _engine_ready = _asyncio.Event()
    _server_config = ServerConfig()
    # TontaubeV1.1 Flash queues requests for its engines itself (tontaube/flash.py).
    # TontaubeV1.1 Turbo on the CPU does the same (tontaube/turbo_cpu.py).
    _request_slots = (contextlib.nullcontext() if _flash() or _turbo_cpu()
                      else _asyncio.BoundedSemaphore(_server_config.max_inflight_requests))
    _stream_calibration: dict = {"value": None, "warned": False}   # StreamCalibration once measured (lifespan)

    async def _calibrate_streaming(engine):
        """Stream CALIBRATION_TEXT once through the normal streaming path; None (fixed default buffer) on failure."""
        from tontaube.stream_calibration import CALIBRATION_INITIAL_SECONDS, CALIBRATION_TEXT, StreamCalibration

        started = time.perf_counter()
        try:
            req = TTSRequest(
                text=list(CALIBRATION_TEXT),
                use_verbalization=getattr(engine, "verbalizer", None) is not None,
                streaming_initial_seconds=CALIBRATION_INITIAL_SECONDS,
            )
            text, preprocessor, segment_controls = _prepare_streaming_request(req, engine)
            timings: list = []
            async for _chunk in engine.generate_streaming(
                text=text, timings=timings, **_streaming_kwargs(req, preprocessor, segment_controls),
            ):
                pass
            calibration = StreamCalibration.from_timings(
                timings, [len(piece) for piece in CALIBRATION_TEXT], time.perf_counter() - started,
            )
        except ValueError as exc:
            logger.warning("Stream calibration failed (%s); streams without streaming_initial_seconds use %.1f s",
                           exc, DEFAULT_STREAMING_INITIAL_SECONDS)
            return None
        except Exception:
            logger.exception("Stream calibration failed; streams without streaming_initial_seconds use %.1f s",
                             DEFAULT_STREAMING_INITIAL_SECONDS)
            return None
        logger.info("Stream calibration: %s", calibration.summary(STREAM_AUTO_MIN_INITIAL_SECONDS,
                                                                  STREAM_CALIBRATION_MARGIN))
        if calibration.rate < 1.0:
            logger.warning(
                "Stream calibration: this machine generates slower than real time (%.2fx); long streams will "
                "pause between chunks whatever the start buffer. Use /predict for long texts.", calibration.rate,
            )
        return calibration

    def _initial_seconds(req: TTSRequest, engine, text) -> float | None:
        """streaming_initial_seconds for this stream: the request's own value (with a warning), else the
        calibrated choice for its segments (tontaube/stream_calibration.py), else the fixed default. The streaming
        model: the request's own value, else None (its own short first chunk)."""
        from tontaube.stream_calibration import quantize_down

        if req.model == STREAM_MODEL_NAME:
            return req.streaming_initial_seconds if "streaming_initial_seconds" in req.model_fields_set else None
        calibration = _stream_calibration["value"]
        pieces = [text] if isinstance(text, str) else list(text)
        config = getattr(engine, "config", None)
        max_tokens = req.max_new_tokens or getattr(config, "max_new_tokens", MAX_SEMANTIC_TOKENS_PER_CHUNK)
        by_tokens = quantize_down((max_tokens - STREAMING_DC_PAD_TOKENS) / DUALCODEC_HZ)
        ceiling = min(MAX_STREAMING_INITIAL_SECONDS, max(MIN_STREAMING_INITIAL_SECONDS, by_tokens))
        chars = [len(piece) for piece in pieces]
        explicit = "streaming_initial_seconds" in req.model_fields_set
        if calibration is None:
            if not STREAM_CALIBRATION and STREAM_CALIBRATION_WARNING and not _stream_calibration["warned"]:
                _stream_calibration["warned"] = True
                logger.warning(
                    "Stream calibration is off: streams without streaming_initial_seconds start with %.1f s of audio, "
                    "which can pause playback on slower machines. STREAM_CALIBRATION=1 measures this machine at "
                    "startup; STREAM_CALIBRATION_WARNING=0 hides this message.", DEFAULT_STREAMING_INITIAL_SECONDS,
                )
            return req.streaming_initial_seconds if explicit else min(DEFAULT_STREAMING_INITIAL_SECONDS, ceiling)
        if explicit:
            needed, pauses = calibration.plan(chars, floor=MIN_STREAMING_INITIAL_SECONDS, ceiling=ceiling,
                                              margin=STREAM_CALIBRATION_MARGIN)
            note = ("; playback may pause on this machine" if req.streaming_initial_seconds < needed or pauses
                    else "; the first audio comes later than needed" if req.streaming_initial_seconds > needed else "")
            logger.warning(
                "streaming_initial_seconds=%.1f set explicitly; the calibrated start buffer for this request "
                "is %.1f s%s", req.streaming_initial_seconds, needed, note,
            )
            return req.streaming_initial_seconds
        initial, pauses = calibration.plan(chars, floor=STREAM_AUTO_MIN_INITIAL_SECONDS, ceiling=ceiling,
                                           margin=STREAM_CALIBRATION_MARGIN)
        log = logger.warning if pauses else logger.info
        log("Stream start buffer %.1f s for %d segment(s), first %d characters%s", initial, len(chars), chars[0],
            "; playback is expected to pause even so" if pauses else "")
        return initial

    @asynccontextmanager
    async def lifespan(_app):
        if REQUIRE_API_KEY and not TTS_API_KEY:
            raise RuntimeError("TTS_API_KEY is required when REQUIRE_API_KEY=1")
        engine = await _get_engine()
        if not (_flash() or _turbo_cpu()):
            logger.info(
                "End-to-end request concurrency limited to %d",
                _server_config.max_inflight_requests,
            )
        if (_enable_streaming and STREAM_CALIBRATION and getattr(engine, "vv_tokenizer", None) is not None
                and _default_model_unloaded(engine) is None):     # it measures the default model's streams
            _stream_calibration["value"] = await _calibrate_streaming(engine)
        _engine_ready.set()
        try:
            yield
        finally:
            _unload_engine()

    app = FastAPI(title="Tontaube TTS API", version=API_VERSION, lifespan=lifespan)

    @app.exception_handler(TTSRequestOptionError)
    async def request_option_error(_request: Request, exc: TTSRequestOptionError):
        return JSONResponse(
            content=_error_body(str(exc), getattr(exc, "code", None)),
            status_code=422,
        )

    @app.exception_handler(EngineBusy)
    async def engine_busy(_request: Request, exc: EngineBusy):
        return JSONResponse(content=_error_body(str(exc), "engine_busy"), status_code=503)

    @app.exception_handler(UnsupportedOption)
    async def unsupported_option(_request: Request, exc: UnsupportedOption):
        return JSONResponse(content=_error_body(str(exc)), status_code=422)

    @app.exception_handler(VoicePromptError)
    async def voice_prompt_error(_request: Request, exc: VoicePromptError):
        return JSONResponse(
            content=_error_body(str(exc)),
            status_code=422,
        )

    if CORS_ALLOWED_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(CORS_ALLOWED_ORIGINS),
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["content-type", "x-api-key"],
        )

    @app.get("/")
    async def root():
        return {"name": "Tontaube TTS API", "docs": "/docs"}

    @app.get("/api")
    async def api_info():
        return {"name": "Tontaube TTS API", "docs": "/docs"}

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/controls")
    async def controls_catalog():
        """Style sliders of the loaded model, for the `controls` / `segment_controls` request fields. A model
        that reads only some request fields (TontaubeV1.1 Flash) also lists those as `fields`, with its name."""
        if not _engine_ready.is_set():
            return JSONResponse(content={"error": "Model still loading"}, status_code=503)
        if _flash():
            engine = await _get_engine()
            return {"controls": [], "model": "TontaubeV1.1 Flash", "fields": sorted(FLASH_FIELDS - {"language"}),
                    "device": _device_label(engine)}
        if _turbo_cpu():
            engine = await _get_engine()
            return {"controls": engine.controls.catalog(), "model": STREAM_MODEL_NAME, "fields": sorted(TURBO_CPU_FIELDS - {"language"}),
                    "device": _device_label(engine)}
        engine = await _get_engine()
        catalog = engine.controls.catalog() if engine.controls is not None else []
        return {"controls": catalog, "device": _device_label(engine)}

    @app.get("/readyz")
    async def readyz():
        if _engine_ready.is_set():
            return {"status": "ready"}
        return JSONResponse(content={"status": "loading"}, status_code=503)

    @app.middleware("http")
    async def tts_api_key_guard(request: Request, call_next):
        if REQUIRE_API_KEY and request.method != "OPTIONS":
            open_paths = {"/", "/api", "/healthz", "/readyz"}
            if request.url.path.startswith("/v1/"):
                # OpenAI clients send the key as a bearer token.
                scheme, _, token = request.headers.get("authorization", "").partition(" ")
                keys = [request.headers.get("x-api-key"), token.strip() if scheme.lower() == "bearer" else None]
                if not any(key and secrets.compare_digest(key.encode(), TTS_API_KEY.encode()) for key in keys):
                    return JSONResponse(content=_openai_error_body("unauthorized", 401),
                                        status_code=status.HTTP_401_UNAUTHORIZED)
            elif request.url.path not in open_paths:
                provided_key = request.headers.get("x-api-key")
                if not provided_key or not secrets.compare_digest(provided_key, TTS_API_KEY):
                    return JSONResponse(
                        content=_error_body("unauthorized"),
                        status_code=status.HTTP_401_UNAUTHORIZED,
                    )
        return await call_next(request)

    def _make_text_preprocessor(req: TTSRequest, engine):
        """Build an async callback that verbalizes + sanitizes a single segment.

        Used by streaming paths so segments are processed just-in-time instead
        of all-upfront, overlapping verbalization with audio generation.
        Returns None if no verbalization is needed (segments already sanitized).
        """
        mode = _require_verbalizer(req, engine)
        if mode == VERBALIZER_CONTEXTUAL:
            # generate_streaming preprocesses segments[0] first; only it continues the prefix.
            pending_context = [_continuation_context(req, engine)]

            async def preprocess(text: str) -> str:
                context, pending_context[0] = pending_context[0], None
                spoken = await _verbalize_segment(engine, text, context)
                logger.debug("verbalizer %s: %r -> %r", mode, text, spoken)
                return sanitize_text_for_tts(spoken)
            return preprocess
        if mode == VERBALIZER_RULES:
            from tontaube import verbalize_rules

            async def preprocess_rules(text: str) -> str:
                spoken = verbalize_rules.verbalize(text)
                logger.debug("verbalizer %s: %r -> %r", mode, text, spoken)
                return sanitize_text_for_tts(spoken)
            return preprocess_rules
        return None

    def _prepare_streaming_request(req: TTSRequest, engine):
        preprocessor = _make_text_preprocessor(req, engine)
        text = _prepare_raw_text(req.text)
        if preprocessor is None:
            text = (
                [sanitize_text_for_tts(segment) for segment in text]
                if isinstance(text, list)
                else sanitize_text_for_tts(text)
            )
        text, segment_controls = _split_with_controls(
            text, req.segment_controls,
            digit_weight=4 if preprocessor is not None else 1,
            chunk_scales=_chunk_scales(req, engine, text, req.segment_controls),
        )
        _require_controls(req, engine, text, segment_controls)
        return text, preprocessor, segment_controls

    def _stream_option_error(req: TTSRequest, transport: Literal["mp3", "opus", "pcm16"]) -> str | None:
        specific = (_flash_option_error(req) if _flash() else _turbo_cpu_option_error(req, stream=True) if _turbo_cpu() else None)
        return specific or _streaming_option_error(req, transport)

    def _stream_inputs(req: TTSRequest, engine) -> tuple:
        """(text, generate_streaming keyword arguments) of a stream request."""
        if _flash():
            return req.text, _flash_kwargs(req)
        if _turbo_cpu():
            text, kwargs = _turbo_cpu_inputs(req, engine)
            rate = _stream_sample_rate(req, engine)
            return text, ({**kwargs, "sample_rate": rate} if rate != getattr(engine, "sample_rate", rate) else kwargs)
        text, preprocessor, segment_controls = _prepare_streaming_request(req, engine)
        initial_seconds = _initial_seconds(req, engine, text)
        kwargs = _streaming_kwargs(req, preprocessor, segment_controls, initial_seconds)
        rate = _stream_sample_rate(req, engine)
        return text, ({**kwargs, "sample_rate": rate} if rate != getattr(engine, "sample_rate", DUALCODEC_SAMPLE_RATE) else kwargs)

    async def _synthesize_stream_model(req: TTSRequest, engine) -> dict:
        """/predict with Turbo on the GPU: its stream (the generation of /stream) collected, then edge trim and encoding
        as for TontaubeV1.1, as the CPU server's /predict does."""
        error = _stream_model_predict_error(req) or _model_error(req, engine)
        if error:
            raise TTSRequestOptionError(str(error), code=getattr(error, "code", None))
        if not engine.can_stream:
            raise TTSRequestOptionError(f"model {STREAM_MODEL_NAME} needs VibeVoice, which this server did not load",
                                        code="vibevoice_unavailable")
        text, kwargs = _stream_inputs(req, engine)
        sample_rate = kwargs.get("sample_rate") or getattr(engine, "sample_rate", DUALCODEC_SAMPLE_RATE)
        pieces = [_float_samples(piece) async for piece in engine.generate_streaming(text=text, **kwargs)]
        audio = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        if not len(audio):
            raise TTSRequestOptionError("text contains nothing to speak")
        if req.trim_silence_padding_ms is not None:
            audio = _trim_boundary_silence(audio, padding_ms=req.trim_silence_padding_ms, sample_rate=sample_rate)
        audio_bytes, mime_type = await _asyncio.to_thread(_encode_audio, audio, req.format, req.bitrate, sample_rate)
        return TTSResponse(
            audio_b64=base64.b64encode(audio_bytes).decode("ascii"),
            mime_type=mime_type,
            sample_rate=sample_rate,
        ).model_dump()

    def _streaming_kwargs(req: TTSRequest, preprocessor, segment_controls=None, initial_seconds=None) -> dict:
        if initial_seconds is None and req.model != STREAM_MODEL_NAME:
            initial_seconds = req.streaming_initial_seconds
        return {
            **({"model": req.model} if req.model != MODEL_VERSION else {}),
            **({"start_mode": req.start_mode} if req.start_mode is not None else {}),
            **({"first_segment": req.first_segment} if req.first_segment is not None else {}),
            **({} if req.quality_guard else {"quality_guard": False}),
            "controls": req.controls,
            "segment_controls": segment_controls,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "top_k": req.top_k,
            "frequency_penalty": req.frequency_penalty,
            "silence_logit_bias": req.silence_logit_bias,
            "seed": req.seed,
            "voice_path": req.voice_path,
            "voice_audio_b64": req.voice_audio_b64,
            "voice_tokens": req.voice_tokens,
            **({"voice_latents": req.voice_latents} if req.voice_latents is not None else {}),
            "prefix_text": req.prefix_text or None,
            "prefix_tokens": req.prefix_tokens,
            "max_new_tokens": req.max_new_tokens,
            "streaming_initial_seconds": initial_seconds,
            "acoustic_temperature": req.acoustic_temperature,
            "acoustic_top_k": req.acoustic_top_k,
            "prompt_max_tokens": req.prompt_max_tokens,
            "text_preprocessor": preprocessor,
            "language": req.language,
            "tag": req.tag,
            "use_system_tag": req.use_system_tag,
        }

    @app.post(
        "/predict",
        response_model=TTSResponse,
        description="Generate one encoded audio response.",
    )
    async def predict(req: TTSRequest):
        if not _engine_ready.is_set():
            return JSONResponse(content={"error": "Model still loading"}, status_code=503)
        if req.format == "pcm16":
            return JSONResponse(content=_error_body('format "pcm16" is for POST /stream only'), status_code=422)
        if req.sample_rate is not None:
            return JSONResponse(content=_error_body(
                "sample_rate is for the streaming routes (/stream, /ws/stream)", "sample_rate_stream_only"), status_code=422)
        if not req.quality_guard:
            return JSONResponse(content=_error_body(
                "quality_guard is for the streaming routes (/stream, /ws/stream)", "quality_guard_stream_only"), status_code=422)
        async with _request_slots:
            engine = None if _flash() or _turbo_cpu() else await _get_engine()
            if engine is not None and _predict_selects_stream_model(req, engine):
                req = req.model_copy(update={"model": STREAM_MODEL_NAME})
                if req.priority == "high":
                    async with get_gate().high():
                        result = await _synthesize_stream_model(req, engine)
                else:
                    result = await _synthesize_stream_model(req, engine)
            else:
                result = await synthesize(req)
        return JSONResponse(content=result)

    @app.post(
        "/encode_voice",
        response_model=EncodeVoiceResponse,
        description="Encode a voice reference once into `voice_tokens` for later requests.",
    )
    async def encode_voice(req: EncodeVoiceRequest):
        if not _engine_ready.is_set():
            return JSONResponse(content={"error": "Model still loading"}, status_code=503)
        if _flash():
            return JSONResponse(content=_error_body("TontaubeV1.1 Flash has one voice and takes no voice tokens"),
                                status_code=422)
        if _turbo_cpu():     # the CPU engine will encode voices (and take preset voices) through the torch encoders
            return JSONResponse(content=_error_body(
                "/encode_voice is not available on the CPU engine yet: this server speaks its preset voices", "cpu_not_yet"),
                status_code=422)
        async with _request_slots:
            engine = await _get_engine()
            unloaded = _default_model_unloaded(engine)    # the tokens are the default model's voice prompt
            if unloaded:
                return JSONResponse(content=_error_body(unloaded), status_code=422)
            started = time.perf_counter()
            if req.voice_tokens:
                rows = req.voice_tokens
            else:
                rows = await _asyncio.to_thread(
                    engine.encode_voice, req.voice_audio_b64, req.prompt_max_tokens, req.n_codebooks,
                )
            latents_of = getattr(engine, "encode_voice_latents", None)
            latents = None
            if latents_of is not None:
                latents = await _asyncio.to_thread(
                    latents_of, voice_audio_b64=req.voice_audio_b64, voice_tokens=req.voice_tokens,
                )
        n_tokens = len(rows[0])
        logger.info(
            "Encoded voice: %d tokens x %d codebooks%s in %.2fs", n_tokens, len(rows),
            f", {len(latents)} latents" if latents is not None else "", time.perf_counter() - started,
        )
        return EncodeVoiceResponse(
            voice_tokens=rows,
            n_tokens=n_tokens,
            n_codebooks=len(rows),
            duration_seconds=n_tokens / DUALCODEC_HZ,
            token_rate_hz=DUALCODEC_HZ,
            model_version=MODEL_VERSION,
            codec=DUALCODEC_CODEC_ID,
            voice_latents=pack_voice_latents(latents) if latents is not None else None,
        )

    # --- Streaming routes ---
    if _enable_streaming:
        async def _audio_sse_generator(pieces, writer, label="STREAM", priority_high: bool = False,
                                       sample_rate: int | None = None, model: str | None = None):
            """Shared SSE audio streaming generator over the engine's audio pieces.

            Yields SSE `data:` lines with base64-encoded audio chunks, each with
            `sample_rate` when one is given (raw PCM, which does not carry it). When
            `priority_high` is true, generation runs inside the priority gate's
            HIGH scope so low-priority requests park between vLLM calls.
            """
            gate_ctx = get_gate().high() if priority_high else None
            rate = {} if sample_rate is None else {"sample_rate": sample_rate}
            if model:  # the model that speaks this stream, named in every audio event
                rate["model"] = model
            async with _request_slots:
                if gate_ctx is not None:
                    await gate_ctx.__aenter__()
                try:
                    chunk_idx = 0
                    t_stream_start = time.monotonic()
                    try:
                        async for audio_chunk in pieces:
                            t0 = time.monotonic()
                            encoded_bytes = writer.write_chunk(audio_chunk)
                            t1 = time.monotonic()
                            audio_b64 = base64.b64encode(encoded_bytes).decode('ascii')
                            event = json.dumps({"index": chunk_idx, "audio_b64": audio_b64, **rate, "done": False})
                            t2 = time.monotonic()
                            if chunk_idx == 0:
                                logger.debug(
                                    "%s first chunk: inference=%.3fs encode=%.3fs "
                                    "serialization=%.3fs total=%.3fs",
                                    label,
                                    t0 - t_stream_start,
                                    t1 - t0,
                                    t2 - t1,
                                    t2 - t_stream_start,
                                )
                            yield f"data: {event}\n\n"
                            chunk_idx += 1
                        final_bytes = writer.close()
                        if final_bytes:
                            audio_b64 = base64.b64encode(final_bytes).decode('ascii')
                            yield f"data: {json.dumps({'index': chunk_idx, 'audio_b64': audio_b64, **rate, 'done': False})}\n\n"
                        yield f"data: {json.dumps({'done': True})}\n\n"
                    except _asyncio.CancelledError:
                        logger.info(
                            "%s client disconnected after %d chunks (%.1fs)",
                            label,
                            chunk_idx,
                            time.monotonic() - t_stream_start,
                        )
                        writer.close()
                        return
                    except Exception:
                        logger.exception("%s streaming request failed", label)
                        writer.close()
                        yield f"data: {json.dumps({'error': 'streaming generation failed', 'done': True})}\n\n"
                finally:
                    if gate_ctx is not None:
                        await gate_ctx.__aexit__(None, None, None)

        async def _stream_response(req: TTSRequest):
            """Build an SSE response (raw PCM16 by default; format "mp3" or "opus"), honoring bitrate and priority."""
            transport = _stream_format(req)
            if transport not in STREAM_FORMATS:
                return JSONResponse(content=_error_body(
                    f"format {req.format!r} is not a stream format; POST /stream outputs pcm16 (default), mp3 or opus"),
                    status_code=422)
            engine = await _get_engine()
            req = _default_stream_model(req, engine)
            option_error = _stream_option_error(req, transport)
            if option_error:
                return JSONResponse(content=_error_body(option_error), status_code=422)
            if transport == "opus":
                try:  # opuslib needs the Opus library (libopus), which Windows and macOS do not have by default
                    from tontaube.opus_stream import OpusStreamEncoder  # noqa: F401
                except Exception as exc:  # noqa: BLE001
                    return JSONResponse(content=_error_body(
                        f"format 'opus' needs the Opus library (libopus), which this server does not have ({exc}); "
                        "use pcm16 or mp3", "opus_unavailable"), status_code=422)
            if not engine.can_stream:
                return JSONResponse(
                    content={"error": "streaming is unavailable because VibeVoice is not loaded"},
                    status_code=503,
                )
            model_error = _model_error(req, engine)
            if model_error:
                return JSONResponse(content=_error_body(model_error), status_code=422)
            sample_rate = _stream_sample_rate(req, engine)     # 422 for 48000 until the upsampler exists
            text, gen_kwargs = _stream_inputs(req, engine)
            # TontaubeV1.1 starts generating on the first read; Flash and the CPU engine take the request here (or refuse: 503).
            pieces = engine.generate_streaming(text=text, **gen_kwargs)
            if transport == "pcm16":
                # The engine's own rate (24 kHz from TontaubeV1.1, 48 kHz from Flash by default), named in every event.
                writer = _PcmWriter(sample_rate, sample_rate)
            elif transport == "opus":
                writer = _OpusFramedWriter(sample_rate, bitrate=_bitrate_number(req.bitrate, bits_per_second=True))
            else:
                writer = Mp3StreamWriter(sample_rate, bitrate=_bitrate_number(req.bitrate, bits_per_second=False))

            return StreamingResponse(
                _audio_sse_generator(pieces, writer, priority_high=req.priority == "high",
                                     sample_rate=sample_rate if transport == "pcm16" else None,
                                     model="TontaubeV1.1 Flash" if _flash() else req.model),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        @app.post(
            "/stream",
            description=(
                "Stream audio chunks as server-sent events. `format`: \"pcm16\" (default) raw 16-bit little-endian "
                "mono PCM at the engine's sample rate (in each event's sample_rate), no codec delay; \"mp3\" MP3 chunks; "
                "\"opus\" the framed Opus of /ws/stream (a uint16 frame count, then each 20 ms frame as a uint16 "
                "length and its bytes). Every event is {index, audio_b64, done}, the audio base64-encoded; the last "
                "is {done: true}. Streaming requires "
                "VibeVoice; bitrate (MP3 and Opus) and priority are honored."
            ),
        )
        async def stream_tts(req: TTSRequest):
            if not _engine_ready.is_set():
                return JSONResponse(content={"error": "Model still loading"}, status_code=503)
            return await _stream_response(req)

        @app.websocket("/ws/stream")
        async def ws_stream_tts(ws: WebSocket):
            origin = ws.headers.get("origin")
            if origin and origin not in CORS_ALLOWED_ORIGINS:
                await ws.close(code=4403)
                return
            if REQUIRE_API_KEY:
                provided_key = ws.headers.get("x-api-key")
                if not provided_key or not secrets.compare_digest(provided_key, TTS_API_KEY):
                    await ws.close(code=4401)
                    return
            await ws.accept()
            try:
                payload = await ws.receive_json()
                req = TTSRequest.model_validate(payload)
                engine = await _get_engine()
                req = _default_stream_model(req, engine)
                option_error = _stream_option_error(req, "opus")
                if option_error:
                    await ws.send_json(_error_body(option_error))
                    await ws.close(code=1008)
                    return
                try:  # opuslib needs the Opus library (libopus), which Windows and macOS do not have by default
                    from tontaube.opus_stream import OpusStreamEncoder as _OpusStreamEncoder
                except Exception as exc:  # noqa: BLE001
                    await ws.send_json(_error_body(f"Opus streaming is unavailable on this server: {exc}"))
                    await ws.close(code=1011)
                    return
                if not engine.can_stream:
                    await ws.send_json({
                        "error": "streaming is unavailable because VibeVoice is not loaded"
                    })
                    await ws.close(code=1013)
                    return
                model_error = _model_error(req, engine)
                if model_error:
                    await ws.send_json(_error_body(model_error))
                    await ws.close(code=1008)
                    return
                try:
                    sample_rate = _stream_sample_rate(req, engine)
                    text, gen_kwargs = _stream_inputs(req, engine)
                except (TTSRequestOptionError, UnsupportedOption) as exc:
                    await ws.send_json(_error_body(str(exc), getattr(exc, "code", None)))
                    await ws.close(code=1008)
                    return
                try:
                    pieces = engine.generate_streaming(text=text, **gen_kwargs)
                except (EngineBusy, UnsupportedOption) as exc:
                    busy = isinstance(exc, EngineBusy)
                    await ws.send_json(_error_body(str(exc), "engine_busy" if busy else None))
                    await ws.close(code=1013 if busy else 1008)
                    return
                opus_enc = _OpusStreamEncoder(
                    sample_rate,
                    bitrate=_bitrate_number(req.bitrate, bits_per_second=True),
                )
                async with _request_slots:
                    gate_ctx = get_gate().high() if req.priority == "high" else None
                    if gate_ctx is not None:
                        await gate_ctx.__aenter__()
                    try:
                        async for audio_chunk in pieces:
                            await ws.send_bytes(opus_enc.encode(audio_chunk))
                        tail = opus_enc.flush()
                        if tail:
                            await ws.send_bytes(tail)
                        await ws.send_json({"done": True})
                    finally:
                        if gate_ctx is not None:
                            await gate_ctx.__aexit__(None, None, None)
            except WebSocketDisconnect:
                pass
            except Exception:
                logger.exception("WebSocket streaming request failed")
                try:
                    await ws.send_json({"error": "streaming generation failed"})
                except Exception:
                    pass

        # --- OpenAI-compatible routes ---
        def _openai_error(message: str, status_code: int) -> JSONResponse:
            return JSONResponse(content=_openai_error_body(message, status_code), status_code=status_code)

        @app.get("/v1/models", description="OpenAI-compatible model list: the served model.")
        async def openai_models():
            name = "TontaubeV1.1 Flash" if _flash() else STREAM_MODEL_NAME if _turbo_cpu() else MODEL_VERSION
            if name == MODEL_VERSION and _engine_ready.is_set():
                name = _openai_model(None, await _get_engine())     # Turbo where it is the only model
            return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "tontaube"}]}

        @app.post(
            "/v1/audio/speech",
            description=(
                "OpenAI-compatible speech (POST /v1/audio/speech). mp3, opus and pcm stream as they are made; "
                "wav, aac and flac come whole."
            ),
            openapi_extra={"requestBody": {"required": True, "content": {
                "application/json": {"schema": OpenAISpeechRequest.model_json_schema()}}}},
        )
        async def openai_speech(request: Request):
            from fastapi.responses import Response

            if not _engine_ready.is_set():
                return _openai_error("Model still loading", 503)
            try:
                body = OpenAISpeechRequest.model_validate(await request.json())
            except ValueError as exc:
                return _openai_error(_validation_message(exc), 400)
            if body.speed is not None and body.speed != 1.0:
                return _openai_error("speed is not supported", 400)
            if body.stream_format not in (None, "audio"):
                return _openai_error(f"stream_format {body.stream_format!r} is not supported; use 'audio'", 400)
            fmt = body.response_format
            if fmt in ("aac", "flac") and not _ffmpeg_found():
                return _openai_error(f"response_format {fmt!r} needs FFmpeg, which this server does not find; "
                                     "use mp3, opus, wav or pcm", 400)
            if fmt == "opus":
                try:
                    import opuslib  # noqa: F401
                except Exception:  # noqa: BLE001
                    return _openai_error("response_format 'opus' needs the Opus library (libopus), which this "
                                         "server does not have; use mp3, wav or pcm", 400)
            engine = await _get_engine()
            if not engine.can_stream:
                return _openai_error("speech is unavailable because VibeVoice is not loaded", 503)
            voice_path = None if _flash() else _openai_voice_path(body.voice)
            try:
                # A Tontaube model name selects that model (refused when this server did not load it); any other
                # name, or none, the model this server serves (_openai_model). Flash has its one model.
                model = None if _flash() else _openai_model(body.model, engine)
                req = TTSRequest(
                    text=body.input,
                    **({"model": model} if model else {}),
                    **({"verbalizer": body.verbalizer} if body.verbalizer is not None else {}),
                    **({"voice_path": voice_path} if voice_path else {}),
                )
                model_error = _model_error(req, engine)
                if model_error:
                    return _openai_error(str(model_error), 400)
                text, gen_kwargs = _stream_inputs(req, engine)
                # The same generation as /stream: Flash's redraws are settled before audio is handed out.
                pieces = engine.generate_streaming(text=text, **gen_kwargs)
            except EngineBusy as exc:
                return _openai_error(str(exc), 503)
            except (TTSRequestOptionError, UnsupportedOption, VoicePromptError) as exc:
                return _openai_error(str(exc), 400)
            sample_rate = gen_kwargs.get("sample_rate") or getattr(engine, "sample_rate", DUALCODEC_SAMPLE_RATE)

            if fmt in ("wav", "aac", "flac"):
                from tontaube.stream_writers import pcm16

                async with _request_slots:
                    try:
                        audio = [pcm16(piece) async for piece in pieces]
                    except Exception:
                        logger.exception("OpenAI speech request failed")
                        return _openai_error("speech generation failed", 500)
                audio = np.concatenate(audio) if audio else np.zeros(0, np.int16)
                if not len(audio):
                    return _openai_error("input contains nothing to speak", 400)
                encoded, _ = await _asyncio.to_thread(
                    _encode_audio, audio, "adts" if fmt == "aac" else fmt, "64k", sample_rate,
                )
                return Response(content=encoded, media_type=OPENAI_MEDIA_TYPES[fmt])

            if fmt == "mp3":
                writer = Mp3StreamWriter(sample_rate, bitrate=64)
            elif fmt == "opus":
                writer = _OggOpusWriter(sample_rate, bitrate=64000)
            else:
                writer = _PcmWriter(sample_rate)

            async def audio_bytes():
                async with _request_slots:
                    try:
                        async for piece in pieces:
                            data = writer.write_chunk(piece)
                            if data:
                                yield bytes(data)
                        tail = writer.close()
                        if tail:
                            yield bytes(tail)
                    except Exception:
                        # Headers are out: end the response without its last chunk, so the client sees an error.
                        logger.exception("OpenAI speech stream failed")
                        raise

            return StreamingResponse(audio_bytes(), media_type=OPENAI_MEDIA_TYPES[fmt],
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()


def server_bind_address() -> tuple[str, int]:
    host = os.getenv("TTS_HOST", "127.0.0.1")
    port = int(os.getenv("TTS_PORT", os.getenv("PORT", "8080")))
    return host, port


def main(*, host: str | None = None, port: int | None = None) -> None:
    import uvicorn
    from tontaube.preflight import main as run_preflight

    run_preflight()
    default_host, default_port = server_bind_address()
    uvicorn.run(
        app,
        host=default_host if host is None else host,
        port=default_port if port is None else port,
    )


if __name__ == "__main__":
    main()
