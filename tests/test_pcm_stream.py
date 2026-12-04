"""Raw PCM16 output of POST /stream (format "pcm16"): the decoded audio without a codec, and its request rules."""
import numpy as np
import torch

from tontaube.config import ServerConfig as Config
from tontaube.main import TTSRequest, _streaming_option_error
from tontaube.stream_writers import Mp3StreamWriter, PcmStreamWriter


def test_pcm_writer_is_the_decoded_audio_as_int16_le():
    audio = torch.tensor([[[0.0, 0.5, -0.5, 1.5, -1.5]]])
    writer = PcmStreamWriter(24000, bitrate=64)
    data = writer.write_chunk(audio)
    assert len(data) == 10 and writer.close() == b""
    samples = np.frombuffer(data, dtype="<i2")
    assert samples.tolist() == [0, 16383, -16383, 32767, -32767]            # clipped like the MP3 writer's input


def test_pcm_chunks_concatenate_to_the_whole_stream():
    audio = torch.randn(1, 1, 4800).clamp(-1, 1)
    writer = PcmStreamWriter(24000)
    parts = [writer.write_chunk(audio[..., :480]), writer.write_chunk(audio[..., 480:])]
    assert b"".join(parts) == PcmStreamWriter(24000).write_chunk(audio)


def test_pcm16_is_a_stream_format_only():
    req = TTSRequest(text="x", format="pcm16")
    assert _streaming_option_error(req, "pcm16") is None
    assert "outputs mp3" in _streaming_option_error(req, "mp3")              # the route picks the transport from format
    assert "outputs opus" in _streaming_option_error(req, "opus")           # not on /ws/stream
    assert _streaming_option_error(TTSRequest(text="x", format="mp3"), "pcm16") is not None
    assert _streaming_option_error(TTSRequest(text="x"), "mp3") is None      # MP3 stays the default


def test_default_lead_in_is_5_ms(monkeypatch):
    monkeypatch.delenv("STREAM_MODEL_LEAD_MS", raising=False)
    assert Config().stream_model_lead_ms == 5
    monkeypatch.setenv("STREAM_MODEL_LEAD_MS", "0")
    assert Config().stream_model_lead_ms == 0
    assert Mp3StreamWriter is not PcmStreamWriter
