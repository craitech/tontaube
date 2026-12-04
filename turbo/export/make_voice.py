"""A voice for the Turbo CPU engine: the voice prompt as the streaming model reads it, as a TTLM file.

  python -m turbo.export voice SPEAKER.npz OUT.voice.bin
  python -m turbo.export voices --voices-dir voices --out cpu/voices        (every voice of voices/manifest.json)

SPEAKER.npz: codes int16 [P, 2] = DualCodec CB0 + CB1 codes of the reference's first 10 s cut to whole 0.4 s units,
latents float32 [3 P / 5, 64] = raw VibeVoice latents of the same audio (tontaube/direct/stream.py encode_voice).
OUT.voice.bin: prompt_codes int32 [P, 2], prompt_lat float32 [Pl, 64] (raw; the engine normalises them as the adapter
does). The CB0 codes are also the CB0 model's voice prompt. The same two arrays are a request's `voice_tokens` (rows 0
and 1) and `voice_latents` on the GPU server.
"""
import sys

import numpy as np

from . import ttlm


def write_voice(codes, latents, out):
    codes, lat = np.asarray(codes).astype(np.int32), np.asarray(latents).astype(np.float32)
    assert codes.ndim == 2 and codes.shape[1] == 2 and lat.ndim == 2 and lat.shape[1] == 64, (codes.shape, lat.shape)
    assert lat.shape[0] == codes.shape[0] * 3 // 5, (codes.shape, lat.shape)
    wr = ttlm.Writer()
    wr.add("prompt_codes", codes)
    wr.add("prompt_lat", lat)
    wr.save(out)


def main(argv=None):
    src, out = (argv or sys.argv[1:])[:2]
    d = np.load(src)
    write_voice(d["codes"], d["latents"], out)


if __name__ == "__main__":
    main()
