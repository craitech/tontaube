# TontaubeV1.1 Turbo on the CPU

The native engine that lets `tontaube serve --model turbo --device cpu` speak TontaubeV1.1 Turbo on an x86-64 Linux CPU,
without a GPU and without using PyTorch. The model, its modes and its request fields are described in the
[main README](../README.md#turbo-on-the-cpu); numbers are in [BENCHMARKS.md](../BENCHMARKS.md#tontaubev11-turbo-on-the-cpu).

## Quick start

```bash
pip install tontaube
tontaube serve --model turbo --device cpu
```

The first start downloads about 1.9 GB of weights (below) and, unless a prebuilt engine fits, compiles it with `g++`.
Every route answers with Turbo: `/stream` and `/ws/stream` stream, `/predict` collects the stream into one response,
and `/v1/audio/speech` takes OpenAI's model names (`tts-1`, ...) or none.
The CPU needs AVX2, FMA and F16C (the engine refuses to start otherwise, with a message); AVX-VNNI and AVX-512 are used
when the CPU has them. `TTS_MODEL=turbo LITE_DEVICE=cpu tontaube preflight` checks the CPU flags, the library and the weights
without starting the server.

From Python, without the server:

```python
from turbo.cpu.engine import Engine

engine = Engine()                                   # weights from Hugging Face on first use, or STREAM_MODEL_PATH
pcm = engine.speak("Welcome to Tontaube.", seed=1)  # float32, 24 kHz
```

## What is here

- `engine/` - the C++ engine: CB0 (int4) and the streaming adapter (see `engine/SOURCE.md` for the
  role of each file), and the decoder, which is Flash's VibeVoice decoder (`flash/engine/vv_dec.h`), so Flash and
  Turbo share it. `turbo_native.cpp` is the C API of the shared library `libturbo_cpu`; `turbo_run` and `turbo_dev`
  are command-line builds for tests and measurements.
- `cpu/` - the Python side: `engine.py` (ctypes, the `Engine` class), `weights.py` (where the files come from),
  `threads.py` (default thread counts), `controls.json` (the style-slider tokens).
- `export/` - the exporters that make the CPU weight files from the TontaubeV1.1-int4 CB0 model and the Turbo adapter
  (`python -m turbo.export cb0|adapter|voices`, see the model repository's `cpu/README.md` for the exact commands).
  Not needed to run the server.
- The server glue is `tontaube/turbo_cpu.py` (queue, 20 ms framing, writers) and the routes in `tontaube/main.py`.

## Weights

- `cpu/` of [TontaubeAI/TontaubeV1.1-Turbo](https://huggingface.co/TontaubeAI/TontaubeV1.1-Turbo) at the revision
  named in `cpu/weights.py` (`v1.1.0`): `cb0.bin` (CB0), `adapter/*.bin`, `voices/*.voice.bin` (preset voices),
  `export.json` (sizes and SHA-256 of every file). `STREAM_MODEL_PATH` names a local copy (the repository or its `cpu/` folder).
- The decoder (`web/vv.bin`) and the optional 48 kHz upsampler (`web/bwe.bin`) come from
  [TontaubeAI/TontaubeV1.1-Flash](https://huggingface.co/TontaubeAI/TontaubeV1.1-Flash) at its pinned revision;
  `FLASH_MODEL_PATH` names a local copy.

## Settings

| Variable | Meaning |
|---|---|
| `STREAM_MODEL_PATH` | Local copy of the Turbo repository (or its `cpu/` folder); nothing is downloaded then |
| `FLASH_MODEL_PATH` | Local copy of the TontaubeV1.1-Flash weights (decoder, upsampler) |
| `STREAM_MODEL_CPU_THREADS` | `cb0,adapter,decoder` threads per engine; default `6,2,4` from 8 physical cores |
| `STREAM_MODEL_ENGINES` | Engines, each answering one request at a time (default 1) |
| `STREAM_MODEL_CPU_QUEUE` | Requests that may wait; the next gets status 503 `engine_busy` (default 8) |
| `STREAM_MODEL_UPSAMPLER` | `1` loads the optional 48 kHz upsampler (AP-BWE) |
| `STREAM_MODEL_SAMPLE_RATE` | `24000` (default) or `48000`: the rate of a stream that names none |
| `TONTAUBE_CACHE_DIR` | Cache of the library and of the per-voice caches (`<dir>/turbo`) |
| `TURBO_BUILD_FROM_SOURCE` | `1`: compile the engine here, never download the prebuilt one |

## Build

The library is built by `flash/common/build.py` with the same code as Flash's libraries: `g++` (C++17), `-O3`, no
`-march` (one library for every x86-64 CPU; the SIMD kernels are chosen at run time). The GitHub release of a version
carries the prebuilt `libturbo_cpu-linux-x86_64-<hash>.so` with `SHA256SUMS`, built on manylinux_2_28 (glibc 2.28 or
newer, no C++ runtime needed); a checkout whose sources differ from the release builds its own.

```bash
uv run python -m flash.common.build OUT_DIR --turbo                  # libturbo_cpu
uv run python -m flash.common.build OUT_DIR --turbo --check WEIGHTS  # then speak one sentence from an empty cache
```

## Tests

```bash
uv run pytest -q tests/test_turbo_build.py tests/test_turbo_defaults.py tests/test_turbo_server.py tests/test_turbo_export.py \
  tests/test_turbo_gpu_predict.py
```

These need no weights. `tests/test_turbo_cpu.py` and `tests/test_turbo_dec_batch.py` use the weights and skip without them.

## Differences from the GPU

A seed gives another take than on the GPU; one attempt per text segment (no CB0-CTC guard, no retries); no word
timestamps; verbalizer `rules` and `off` only; one default voice, a preset voice (`voice_path` of the preset's sample file, or the voice name on the OpenAI route), or a voice sent as `voice_tokens` with `voice_latents`
(cloning from audio and `/encode_voice` are not on the CPU yet); per-segment sliders are not available yet. The full list
is in the [main README](../README.md#turbo-on-the-cpu).
