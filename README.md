<p align="center">
  <img src="https://raw.githubusercontent.com/craitech/tontaube/v1.4.2/assets/tontaube-logo.png" alt="Tontaube" width="180">
</p>

<h1 align="center">Tontaube</h1>

Text-to-speech models by Tontaube.

> The API client for tontaube.ai is `tontaube-client`. Until 0.2 the PyPI name `tontaube` was that client;
> `pip install 'tontaube<1'` still installs it.

| | TontaubeV1.1 | TontaubeV1.1 Turbo | TontaubeV1.1 Flash |
|---|---|---|---|
| Best for | Expressive voices, voice cloning, long-form speech | Low-latency streaming with the base model's quality, voice cloning and expressive voices | Fastest streaming, on-device |
| Languages | English and German, plus Spanish, French, Italian, Dutch and Portuguese | Same as TontaubeV1.1 (English and German, plus Spanish, French, Italian, Dutch and Portuguese) | English |
| Voices | Voice cloning, preset voices, style sliders | Voice cloning, preset voices, style sliders (the sliders act on CB0, which Turbo shares with the base) | One voice (Marcus) |
| Runs on | NVIDIA GPU or CPU, as a server | NVIDIA GPU as a server (from 4 GB of memory), or the CPU of a Linux x86-64 machine | NVIDIA GPU, CPU (Linux, Windows, macOS) or inside Chrome; natively on phones in development |
| Speed | Median 192 ms to first audio, about 13x real time for one request (RTX 5090, 4-bit; [numbers](#serving-performance)) | First audio about 25 ms, about 22x real time per stream (RTX 5090); about real time or a little faster on an 8-core desktop CPU ([numbers](https://github.com/craitech/tontaube/blob/v1.4.2/BENCHMARKS.md#tontaubev11-turbo)) | About 25-30x real time per stream (RTX 3090; [numbers](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md)) |
| Weights | [TontaubeV1.1-int4](https://huggingface.co/TontaubeAI/TontaubeV1.1-int4) · [TontaubeV1.1](https://huggingface.co/TontaubeAI/TontaubeV1.1) | [TontaubeV1.1-Turbo](https://huggingface.co/TontaubeAI/TontaubeV1.1-Turbo) | [TontaubeV1.1-Flash](https://huggingface.co/TontaubeAI/TontaubeV1.1-Flash) |
| Weights license | Tontaube Community Model License | Tontaube Community Model License | Apache 2.0 |
| Get started | [Quick start](#quick-start) | [Turbo on the CPU](#tontaubev11-turbo-on-the-cpu) · [TontaubeV1.1 Turbo](#tontaubev11-turbo) | [Quick start](#tontaubev11-flash) · [flash/](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md) · [Try it in your browser](https://huggingface.co/spaces/TontaubeAI/TontaubeV1.1-Flash) |

TontaubeV1.1 Turbo is the base model TontaubeV1.1
optimised for streaming: it keeps the same CB0 model and the same features and
restarts at every text segment, so audio leaves the server in short steps
(`/stream` sends raw PCM by default). On an RTX 5090 (start mode `fast`) the first
audio arrives after about 25 ms, the first sound after about 40 ms, and a
stream runs at about 22x real time. Its quality is close to the base model's, with
slightly lower voice similarity; it may do better in languages other than
English. It also runs on the CPU of a Linux x86-64 machine, without a GPU and without using PyTorch, at about real
time on an 8-core desktop CPU. See [TontaubeV1.1 Turbo](#tontaubev11-turbo) and
[Turbo on the CPU](#turbo-on-the-cpu).

TontaubeV1.1 Flash is a small English model that
streams speech at about 25-30x real time on an NVIDIA GPU and at about 2-4x
real time on a CPU. It comes with a Chrome extension that reads web pages
aloud on your own computer. See [flash/](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md), or
[try it in your browser](https://huggingface.co/spaces/TontaubeAI/TontaubeV1.1-Flash).

The rest of this page covers TontaubeV1.1.

TontaubeV1.1 is a multilingual text-to-speech model by Tontaube. It is designed
for expressive voice cloning, long-form speech, and low-latency streaming, with
first-class support for English and German and additional support for Spanish,
French, Italian, Dutch, and Portuguese.

This repository contains its inference server. By default it runs the 4-bit
model on small NVIDIA GPUs or on CPUs; a vLLM backend serves the full-precision
model on larger GPUs. The model weights are distributed separately. All enabled
models are downloaded from their original Hugging Face repositories on first
use and reused from local caches on subsequent starts.

[Model weights (4-bit)](https://huggingface.co/TontaubeAI/TontaubeV1.1-int4) ·
[Model weights (full precision)](https://huggingface.co/TontaubeAI/TontaubeV1.1) ·
[Technical report (TontaubeV1)](https://tontaube.ai/papers/tontaube-v1-technical-report.pdf) ·
[Try Tontaube online](https://tontaube.ai/playground)

## Quick start

You need Linux, Python 3.12, an NVIDIA GPU (Ampere or newer) or an x86-64 CPU,
FFmpeg, and the Opus runtime. Install the server from PyPI and start it:

```bash
pip install tontaube        # or: uv tool install --python 3.12 tontaube
tontaube serve
```

On first startup, Tontaube downloads all enabled models into local caches; later
starts reuse them. The API is available at `http://127.0.0.1:8080` after model
loading finishes (check with `curl --fail http://127.0.0.1:8080/readyz`). Then
generate a WAV with the bundled Marcus voice from another terminal:

```bash
curl --silent --show-error --fail http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' \
  -d '{"text":"Welcome to Tontaube.","language":"english","tag":"conversational","format":"wav"}' \
| python3 -c 'import base64,json,sys; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["audio_b64"]))' \
> welcome.wav
```

The same request in Python:

```python
import base64, requests

r = requests.post("http://127.0.0.1:8080/predict", json={
    "text": "Welcome to Tontaube.", "language": "english", "tag": "conversational", "format": "wav"})
open("welcome.wav", "wb").write(base64.b64decode(r.json()["audio_b64"]))
```

A PyPI install resolves the dependencies freshly; the checkout below, with its
`uv.lock`, is the tested environment. For the `cpu` and `cu126` extras
(`tontaube[cpu]`, `tontaube[cu126]`) add the PyTorch index
(`--extra-index-url https://download.pytorch.org/whl/cpu` or `/cu126`). The vLLM
backend runs only from a checkout (`uv run --extra vllm`). For TontaubeV1.1 Turbo
see [its section](#tontaubev11-turbo).

### From a checkout

Needs [`uv`](https://docs.astral.sh/uv/getting-started/installation/) as well.
Clone the release and start the server:

```bash
git clone --branch v1.4.2 --depth 1 https://github.com/craitech/tontaube.git
cd tontaube
uv run --python 3.12 --frozen tontaube serve
```

`uv` creates the environment and installs the locked dependencies. Requests
are the same as above.

### Cloning a voice and verbalization

Clone a voice from a local audio file by sending it with the request. Use about
5–60 seconds of clean, single-speaker speech; longer references generally give
stronger conditioning, up to the one-minute prompt cap.

```bash
VOICE_FILE=/path/to/reference.wav
python3 -c 'import base64,json,sys; print(json.dumps({"text":"This voice was cloned from a local reference.","language":"english","tag":"conversational","voice_audio_b64":base64.b64encode(open(sys.argv[1],"rb").read()).decode(),"format":"wav"}))' "$VOICE_FILE" \
| curl --silent --show-error --fail http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' \
  --data-binary @- \
| python3 -c 'import base64,json,sys; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["audio_b64"]))' \
> cloned.wav
```

English text verbalization (digits, dates, times, money, units and abbreviations
read as words) is chosen per request with `"verbalizer"`: `"rules"` (the rule
verbalizer of Flash), `"contextual"` (the model verbalizer, which needs the
server started with `ENABLE_VERBALIZATION=1` and about 2.5 GiB of additional GPU
memory) or `"off"`. TontaubeV1.1 and Turbo default to `"off"`, Flash to `"rules"`. See
[Verbalization](#verbalization).

The verbalizer also runs on its own, without the speech models, for use with
any text-to-speech system:

```bash
uv run tontaube verbalize report.txt      # prints the spoken text
uv run tontaube verbalize --serve         # API on 127.0.0.1:8081

curl -s http://127.0.0.1:8081/v1/verbalize \
  -H 'Content-Type: application/json' \
  -d '{"text": "It costs $5."}'
# {"text":"It costs five dollars."}
```

`text` may also be a list of strings. Long texts are cut at paragraphs
internally, and texts that arrive together share model passes. On an RTX 3090
a sentence takes from a few milliseconds to about a tenth of a second, depending
on how much has to be rewritten, and a 20,000-character report about 2 seconds.

### Browser interface

With the API still running, start the optional UI in a second terminal:

```bash
uv run tontaube ui
```

Open `http://127.0.0.1:3000/`. It targets the local API by default, while its
**Server URL** field can point to a remote Tontaube server. The UI and inference
API are separate processes and can be started independently. A machine hosting
only the UI can use `python3 -m tontaube.ui_server` without installing the GPU
environment. A remote API must allow the UI's exact origin through
`TTS_CORS_ORIGINS`.

The UI supports bundled voice selection, local voice-reference uploads, style
sliders, sampling and acoustic controls, WAV/MP3/Opus responses, PCM, MP3 and Opus streaming,
instant playback, and downloads. It reads its own `voices/` directory and
uploads the selected audio file with each request, so a remote inference server
does not need the sample files. References live together in `voices/samples/`;
optional language and style metadata in `voices/manifest.json` controls language
filtering and groups the voice menu by style.

### TontaubeV1.1 Turbo on the CPU

On a Linux x86-64 machine with AVX2, FMA and F16C the same package serves
Turbo on the CPU, without a GPU, and it does not use PyTorch. The first start downloads about 1.9 GB of weights (the `cpu/` folder of
[TontaubeV1.1-Turbo](https://huggingface.co/TontaubeAI/TontaubeV1.1-Turbo) and Flash's decoder) and, unless a prebuilt
engine fits, compiles the engine with `g++`:

```bash
pip install tontaube
tontaube serve --model turbo --device cpu
```

Then stream a text (`/stream` sends raw 16-bit PCM in server-sent events; the stream starts after about a second):

```python
import base64, json, wave, requests

audio, rate = b"", 24000
r = requests.post("http://127.0.0.1:8080/stream", stream=True, json={
    "text": "Welcome to Tontaube.", "language": "english", "start_mode": "fast"})
for line in r.iter_lines():
    if line.startswith(b"data: "):
        event = json.loads(line[6:])
        if event.get("audio_b64"):
            audio += base64.b64decode(event["audio_b64"])
            rate = event.get("sample_rate", rate)
with wave.open("welcome.wav", "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(audio)
```

Speed, the settings, the 48 kHz option and what differs from the GPU are in
[Turbo on the CPU](#turbo-on-the-cpu). For a container, see `Dockerfile.cpu`
(`-e TTS_MODEL=turbo`, [flash/](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md#server)).

### TontaubeV1.1 Flash

With the same checkout, speak a text with Flash on an NVIDIA GPU (Linux) or on
the CPU (Linux, Windows and macOS on Apple silicon). The weights and, on the
CPU, the prebuilt engine are downloaded on first use:

```bash
uv run python flash/speak.py "Welcome to Tontaube Flash." --wav flash.wav
uv run python flash/speak.py --device cpu "Welcome to Tontaube Flash." --wav flash.wav
```

| | Tested on | Speed |
|---|---|---|
| GPU engine (command line, server) | Linux with an NVIDIA GPU | about 25-30x real time per stream, over 100x across many streams at once (RTX 3090); first audio after about 10 ms |
| CPU engine (command line, server) | Linux, Windows, macOS (Apple silicon) | about 2-4x real time, depending on the CPU |
| Chrome extension | Linux, Windows | about 2x real time on a desktop, 3-6x with its graphics card |
| [Demo page](https://huggingface.co/spaces/TontaubeAI/TontaubeV1.1-Flash) on a phone | Chrome on Android | about real time (Pixel 8) |
| Phone engine (native) | in development | TBD |

To host it with the server instead, with the same `/predict`, `/stream` and `/ws/stream` requests
(without TontaubeV1.1's voice and style fields):

```bash
uv run tontaube serve --model flash --device gpu
uv run tontaube serve --model flash --device cpu
```

On Linux without an NVIDIA GPU, add `--extra cpu` to every `uv run` command
for PyTorch's much smaller CPU-only build, for example
`uv run --extra cpu tontaube serve --model flash --device cpu`.

For CPU hosting, `Dockerfile.cpu` builds a small image (see
[flash/](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md#server)). The default environment does not include
vLLM; `uv sync --extra vllm` adds it for TontaubeV1.1's
[vLLM backend](#vllm-backend).

To have web pages read aloud on your own computer, load `flash/extension` in
Chrome (*Load unpacked* on `chrome://extensions`). See
[flash/](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md) for the extension's settings, Windows and macOS, the
options, the Python API and the server.

## Installation details

### Requirements

The supported reference setup is Linux with Python 3.12, on an NVIDIA GPU with
bf16 support (Ampere or newer) or on an x86-64 CPU with AVX2, FMA, and F16C and
a C++ compiler. A Pascal GPU (GTX 10 series) also works, with the CUDA 12.6
PyTorch build and decode kernels for GPUs without tensor cores, both
[selected automatically](#gpus-the-default-pytorch-build-does-not-support). On
Debian or Ubuntu, install the native audio packages with:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libopus0 python3.12-venv
```

`python3.12-venv` is what `python3.12 -m venv` needs on Debian and Ubuntu. Disk: about 25 GB for all three
ways to serve (default model, Turbo on the GPU, Turbo on the CPU): the environment about 8 GB, pip's cache
about 4 GB (`pip install --no-cache-dir` skips it), the models about 13.5 GB; the default model alone downloads
about 8.6 GB, Turbo on the CPU about 1.9 GB.

TontaubeV1.1 does not support native Windows, macOS, or non-NVIDIA
accelerators; Windows users can use a CUDA-enabled WSL2 Linux environment
(TontaubeV1.1 Flash runs natively on Windows and macOS on the CPU). The default backend loads
in about 4 GiB of GPU memory and peaks at about 6.5 GiB. The
[vLLM backend](#vllm-backend) needs at least 24 GiB.

The application pins the Tontaube weights and upstream model revisions for
release `v1.4.2`. For a later release, use its matching source tag; do not mix
model bundles and inference code from different releases. `HF_TOKEN` is
optional (for example to avoid Hugging Face rate limits).

The English verbalizer is downloaded only with `ENABLE_VERBALIZATION=1`.
VibeVoice is enabled by default; set `ENABLE_VIBEVOICE=0` to avoid downloading
and loading it. Without VibeVoice, non-streaming requests use raw DualCodec
output and the streaming routes are unavailable.

`tontaube serve` runs model preflight automatically before CUDA initialization.
Run `uv run tontaube preflight` separately only to diagnose model resolution
without starting the server.

### GPUs the default PyTorch build does not support

The default PyTorch wheels (CUDA 12.8) have no kernels for Pascal and older
GPUs (compute capability below 7.0, such as the GTX 10 series). Before any model
is downloaded, `tontaube serve` compares the GPU with the installed build. If
the build does not support it but the CUDA 12.6 build does, a uv checkout
restarts itself in a separate environment, `.venv-cu126`, and prints a line
saying so; the first start downloads several GB (the environment takes about
9 GB on disk). Other installs stop with the commands below. Nothing changes
for supported GPUs, CPU runs, or machines without a GPU.

To select the build yourself, or to install it without the automatic restart:

```bash
UV_PROJECT_ENVIRONMENT=.venv-cu126 uv run --frozen --extra cu126 tontaube serve
```

Without `UV_PROJECT_ENVIRONMENT`, `uv run --frozen --extra cu126` switches the
regular `.venv` to the CUDA 12.6 build.

With pip, in a fresh virtual environment (the extra index carries the CUDA 12.6
wheels):

```bash
python -m pip install --no-deps --require-hashes \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r requirements-pip-cu126.lock
python -m pip install --no-deps --no-build-isolation .
```

`TONTAUBE_TORCH_VARIANT` controls the check: `auto` (default), `default` to
disable it, or `cu126` to always use the CUDA 12.6 build. A GPU older than
compute capability 5.0 supports neither build; use `LITE_DEVICE=cpu`. The vLLM
backend always uses the default build.

These GPUs also have no tensor cores, which the lite backend's decode kernels
(the quantized matrix-vector products and the attention over the KV cache) are
built for: without them, those kernels do many times the necessary work. On
GPUs below compute capability 7.0 the lite backend therefore decodes with
kernels made of plain fp32 multiply-adds instead; Volta and newer GPUs (compute
capability 7.0 and up) keep the tensor-core kernels unchanged. `LITE_FMA_KERNELS` controls the choice: `auto`
(default) as described, `on` to use the multiply-add kernels on every GPU, or
`off` to use the tensor-core kernels on every GPU, for example to compare the
two or to rule out the custom kernels when diagnosing a problem.

### Explicit environment setup

The quick-start command handles environment creation automatically. To prepare
the environment separately instead, run:

```bash
uv sync --frozen --python 3.12
uv run tontaube serve
```

With the `vllm` extra, do not replace `uv sync --frozen` with an unconstrained
`pip install`. A stale protobuf upper bound published by a transitive DualCodec
dependency conflicts with vLLM's current protobuf requirement; the repository
contains the tested, narrow override and lock file. Use the dedicated pip
procedure below instead.

### pip

The checked-in `requirements-pip.lock` contains the same resolved environment
as `uv.lock` with the vLLM extra, including hashes. Install every locked dependency without
re-resolving upstream metadata, then install Tontaube itself:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --require-hashes -r requirements-pip.lock
python -m pip install --no-deps --no-build-isolation .
tontaube serve
```

`--no-deps` is intentional here: the complete dependency set is already in the
lock file, and resolving it again would reintroduce AudioTools' obsolete
protobuf constraint. Regenerate `requirements-pip.lock` from `uv.lock` for each
release rather than editing it manually.

### Docker

Docker is available for deployments that want the CUDA and PyTorch stack
encapsulated in an image. Install Docker Engine and the NVIDIA Container
Toolkit, then build and run:

```bash
docker build -t tontaube:1.4.2 .

docker run --rm --gpus all --ipc=host \
  -p 127.0.0.1:8080:8080 \
  -v tontaube-hf-cache:/root/.cache/huggingface \
  -v tontaube-cache:/root/.cache/tontaube \
  tontaube:1.4.2
```

The named volumes preserve downloaded models and the prepared VibeVoice
acoustic component across container runs. `-e HF_TOKEN` is optional (for example to avoid Hugging Face rate limits).

The same image serves TontaubeV1.1 Flash with `-e TTS_MODEL=flash`. For Flash
on a CPU, `Dockerfile.cpu` builds a much smaller image without CUDA or vLLM;
see [flash/](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md#server).

## Highlights

- Synthesis with bundled voices and zero-shot cloning from an audio reference
- `audiobook`, `conversational`, and `agentic` speaking styles
- Five style sliders: speaking rate, pauses, intonation, pitch, and crisp articulation
- Long-form generation with boundary-aware text and audio chunking
- Low-latency PCM, MP3 and Opus streaming
- Character-level text tokenization and multilingual language conditioning
- 4-bit weights for small GPUs and CPUs by default, or full precision on vLLM
- Optional English text verbalization, disabled by default

## Examples

These MP3 samples were normalized to a consistent speech listening level. The
German sample was generated with TontaubeV1.

### Audiobook

**English 1**

<audio controls preload="none" src="assets/showcase/english-audiobook-01.mp3"></audio>

[Download MP3](https://github.com/craitech/tontaube/blob/v1.4.2/assets/showcase/english-audiobook-01.mp3)

**English 2**

<audio controls preload="none" src="assets/showcase/english-audiobook-02.mp3"></audio>

[Download MP3](https://github.com/craitech/tontaube/blob/v1.4.2/assets/showcase/english-audiobook-02.mp3)

**English 3**

<audio controls preload="none" src="assets/showcase/english-audiobook-03.mp3"></audio>

[Download MP3](https://github.com/craitech/tontaube/blob/v1.4.2/assets/showcase/english-audiobook-03.mp3)

**German 1**

<audio controls preload="none" src="assets/showcase/german-audiobook-01.mp3"></audio>

[Download MP3](https://github.com/craitech/tontaube/blob/v1.4.2/assets/showcase/german-audiobook-01.mp3)

### Agentic

**English 1**

<audio controls preload="none" src="assets/showcase/english-agentic-01.mp3"></audio>

[Download MP3](https://github.com/craitech/tontaube/blob/v1.4.2/assets/showcase/english-agentic-01.mp3)

**English 2**

<audio controls preload="none" src="assets/showcase/english-agentic-02.mp3"></audio>

[Download MP3](https://github.com/craitech/tontaube/blob/v1.4.2/assets/showcase/english-agentic-02.mp3)

## How it works

Tontaube represents speech with four DualCodec codebooks at 12.5 Hz. CB0
predicts semantic audio tokens autoregressively. CB1, CB2, and CB3 predict the
remaining acoustic codebooks from the completed lower-codebook rows. Acoustic
chunks are independent of preceding acoustic chunks and can therefore be
generated in parallel, so the voice stays the same across a long text.

CB0 is based on Qwen3-1.7B; CB1-CB3 are based on Qwen3-0.6B. Each stage uses a
Tontaube audio-token output head. DualCodec supplies the discrete speech
representation, while a reduced VibeVoice acoustic encoder/decoder is used for
output re-encoding and streaming decode; a small VibeVoice adapter refines the
acoustic latent before decoding. The optional verbalizer is a separately
trained model that converts written English into a more suitable spoken form
before synthesis.

Text is tokenized primarily at the character level. Explicit text and audio
boundaries, together with shared non-linear position IDs across codebooks, keep
the modalities aligned while allowing long texts to continue without audible
cuts. The complete serialization and position-ID scheme is described in the
[technical report](https://tontaube.ai/papers/tontaube-v1-technical-report.pdf).

### Model architecture

| Predictor | Role | Transformer blocks | Width | Stored parameters |
|---|---|---:|---:|---:|
| CB0 | Semantic audio and duration | 28 | 2,048 | 1,854,352,386 |
| CB1 | Acoustic refinement | 16 | 1,024 | 448,960,512 |
| CB2 | Acoustic refinement | 8 | 1,024 | 327,307,264 |
| CB3 | Acoustic refinement | 4 | 1,024 | 268,577,792 |
| **Total** |  | **56** |  | **2,899,197,954** |

### Serving performance

With the default 4-bit model on one NVIDIA GeForce RTX 5090 and the process
warmed, streaming reaches a median of 192 ms to first audio, and synthesis runs
at about 13 times real time for one request and 21–23 times real time across
batched requests (with `MAX_NUM_SEQS_PER_CB=32,32,32,32`). Startup, model
loading, and network latency are excluded.

### Evaluation (TontaubeV1)

The results below were measured with TontaubeV1, the previous release, not with
TontaubeV1.1.

The LLM-as-a-judge pairwise audiobook-reading benchmark contains 400 fixed
English passages of 250--500 characters. For each passage, Gemini 3.1 Pro
Preview judges the same output pair twice, once in each presentation order, on
prosody and word-by-word correctness. A TontaubeV1 preference, tie, or
comparator preference scores 1, 0.5, or 0; the figure reports the mean over all
800 order-balanced judgments. A score of 50% denotes parity. Whiskers show 95%
passage-cluster bootstrap intervals; labels beneath the points give tie rates
across individual judge calls.

<p align="center">
  <img src="https://raw.githubusercontent.com/craitech/tontaube/v1.4.2/assets/llm-judge-results.png" alt="TontaubeV1 preference scores against ElevenLabs Flash v2.5, Fish Audio S2 Pro, Gradium, and Cartesia on prosody and correctness.">
</p>

<details>
<summary>Exact preference scores</summary>

| Comparator | Prosody preference | Correctness preference |
|---|---:|---:|
| ElevenLabs Flash v2.5 | 50.1% | 48.9% |
| Fish Audio S2 Pro | 82.1% | 49.6% |
| Gradium API, April 2026 | 86.2% | 54.6% |
| Cartesia Sonic 3 | 82.3% | 60.8% |

</details>

TontaubeV1 uses semantic sampling temperature `0.55` and acoustic temperature
zero in these comparisons. Each waveform is independently normalized to an
average level of -20 dBFS before judging. Fish Audio uses the same frozen
cloning reference as TontaubeV1. ElevenLabs, Gradium, and Cartesia instead use
fixed provider voices while TontaubeV1 uses the cloning reference. Although
voice identity and timbre are excluded from the rubric, prosody is not fully
separable from the reference; this asymmetry may favor TontaubeV1 in those
three comparisons.

This automated evaluation measures English reading prosody and text
correctness. It does not establish voice similarity, overall sound quality,
multilingual quality, long-form continuity, or streaming quality. The
[technical report](https://tontaube.ai/papers/tontaube-v1-technical-report.pdf)
documents the full methodology, judge instructions, and further limitations.

## Model sources and runtime assets

By default, the Tontaube model (`TontaubeAI/TontaubeV1.1-int4`, or
`TontaubeAI/TontaubeV1.1` with the vLLM backend), DualCodec, W2V-BERT, and the
optional verbalizer and VibeVoice source weights are resolved with Hugging Face
Hub and cached under its configured cache directory. The reduced VibeVoice
acoustic model produced from the pinned upstream snapshot is cached separately
under `~/.cache/tontaube`.

Set `CB0_MODEL_PATH`, `CB1_MODEL_PATH`, `CB2_MODEL_PATH`, or `CB3_MODEL_PATH`
to override individual codebooks with local directories. Setting `MODEL_PATH`
uses `<MODEL_PATH>/cb0` through `<MODEL_PATH>/cb3` for all codebooks without
changing where the upstream runtime models resolve. DualCodec, W2V-BERT, and
the prepared VibeVoice acoustic model each have an independent local-path
override. Repository and revision variables provide the corresponding remote
overrides.

Besides `cb0/`–`cb3/`, the model folder holds the CB0-CTC checkpoint
(`cb0/cb0_ctc.pt`), which lets the server regenerate English pieces that
skipped text, the VibeVoice adapter (`vibevoice_adapter.pt`), and in
TontaubeV1.1-int4 the 4-bit layers (`int4/`). The server uses them
automatically.

`tontaube preflight` downloads and prepares enabled generation models, then validates all
required files before GPU initialization. It does not download VibeVoice or the
verbalizer when the corresponding feature is disabled. MossFormer2 is loaded
separately on the first non-streaming request that enables it.
The interactive OpenAPI documentation is available at
`http://127.0.0.1:8080/docs` after startup.

## Generate speech

`POST /predict` returns JSON containing base64-encoded audio. This example
writes the generated WAV to `tontaube.wav`:

```bash
curl --silent http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' \
  -d '{
    "text": "Welcome to Tontaube.",
    "language": "english",
    "tag": "conversational",
    "temperature": 0.7,
    "format": "wav"
  }' \
| python3 -c 'import base64,json,sys; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["audio_b64"]))' \
> tontaube.wav
```

The defaults are temperature `0.7` and frequency penalty `0.1`. A lower
temperature favors correctness; a higher one can sound more expressive. Pieces
that come out too fast or too slow, or that skip text, are regenerated
automatically (up to five attempts in total). `use_system_tag: false` omits the
language/style control block; it defaults to `true`, using the selected
`language` and `tag`.

The models read text one character at a time (168 supported characters, see
`tontaube/model/text_vocab.py`). Other Latin-script letters lose their accents, and
other scripts, emoji, and control-token markup are removed; a request with no
readable characters left is rejected with status 422.

For voice cloning, provide one of:

- `voice_audio_b64`: base64-encoded reference audio in any FFmpeg-supported format
- `voice_tokens`: precomputed semantic and acoustic prompt-token rows
- `voice_path`: an audio path inside the server's configured `VOICE_PATH`

When no voice source is supplied, the server uses the bundled Marcus reference.
`prompt_max_tokens` can cap CB0 at 1--750 voice-prompt tokens; the later
codebooks apply their own smaller caps. Reference audio should contain clean
speech from one speaker; very quiet or very loud references are brought to a
normal level before encoding.

To encode a reference once and reuse it, send it to `POST /encode_voice` as
`voice_audio_b64` (same formats and size limit; the first 60 seconds are
encoded). The response's `voice_tokens` (row 0 semantic, then the acoustic
rows) with the default codebook count can be passed unchanged to `/predict`,
`/stream`, and `/ws/stream`; it also reports `n_tokens`, `n_codebooks`,
`duration_seconds` (`n_tokens / 12.5`), `token_rate_hz`, `model_version`, and
`codec` (`dualcodec_12hz_v1`).
`prompt_max_tokens` (1--750) shortens the returned rows; omitted, the full
encoding is returned. `n_codebooks` (1--8) selects how many DualCodec levels to
return; omitted, the 4 the generation routes accept. The encoding also enters
the server's voice-prompt cache, so a later request with the same
`voice_audio_b64` skips the encode.

The response also holds `voice_latents`, the voice for Turbo (below): its
VibeVoice latents over the first 10 seconds, as an object that describes
itself, `{"codec": "vibevoice_acoustic_v1", "dtype": "float16", "shape":
[frames, 64], "data": "<base64>"}` (7.5 frames per second, about 13 KB of JSON
for 10 seconds; `null` on a server without VibeVoice). Store it as it is and
send it back with the `voice_tokens`: Turbo then takes the voice without its
audio. Latents of another `codec` are refused with status 422. For a voice whose
audio is gone, send its tokens instead of the audio (`"voice_tokens"`, best all
8 rows from `n_codebooks: 8`): they come back unchanged with `voice_latents`
encoded from the tokens decoded to audio.

```bash
python3 -c 'import base64,json,sys; print(json.dumps({"voice_audio_b64": base64.b64encode(open(sys.argv[1],"rb").read()).decode()}))' voices/samples/Marcus.mp3 \
| curl --silent http://127.0.0.1:8080/encode_voice -H 'content-type: application/json' --data-binary @-
```

The bundled catalogue includes 39 standard voices as MP3 references across all
seven languages, plus seven legacy audio voices. Marcus is the default.
Select a voice in the UI, or use `"voice_path": "samples/Marcus.mp3"` with
the default bundled voice directory. Add your own audio files to
`voices/samples/`; see [voice catalogue metadata](https://github.com/craitech/tontaube/blob/v1.4.2/voices/README.md).

### Verbalization

`"verbalizer"` (on `/predict`, `/stream`, `/ws/stream` and `/v1/audio/speech`) chooses
how the English text is turned into words before it is spoken:

- `"rules"`: the rule verbalizer of Flash (numbers, dates, times, money, units,
  abbreviations), also for TontaubeV1.1 and Turbo. It is Flash's own code (`flash/text`,
  C++ called through `ctypes` by `flash.common.frontend`, built on first use if
  the library is not prebuilt), shared by one instance in
  `tontaube/verbalize_rules.py`; a server without a compiler or the library answers
  422.
- `"contextual"`: the model verbalizer (`tontaube/verbalizer.py`), which reads the text
  in context. The server needs `ENABLE_VERBALIZATION=1`; without it 422.
- `"off"`: the text as written.

Omitted, the default is `"off"` on TontaubeV1.1 and Turbo and `"rules"` on Flash. The legacy
`"use_verbalization"` still works: `true` is `"contextual"` on TontaubeV1.1 and Turbo and
`"rules"` on Flash, `false` is `"off"`; sent together with `verbalizer`, the two
must agree (422 otherwise). Every mode is English only (422 for another
language), and `"contextual"` on Flash is refused (its server loads no model
verbalizer). The streaming routes, Turbo's included, verbalize the first text segment before
generation and each later one just in time, while the audio before it plays (the
same opt-in as for the base model).

### Style sliders

TontaubeV1.1 has five style sliders. Pass them as `controls`, one step per
slider from `0` (low end) to the highest step; a slider left out keeps the
model's own choice:

| Slider | Steps | Low end (0) | High end |
|---|---|---|---|
| `rate` | 0–4 | much slower | much faster |
| `pause` | 0–4 | fewer, shorter pauses | more, longer pauses |
| `pitch_range` | 0–5 | flat monotone | very expressive |
| `pitch_level` | 0–4 | low, deep voice | high voice |
| `legato` | 0–2 | crisp staccato | normal articulation |

`legato` is one-sided: step 2 is the model's normal articulation and the
crisp steps 0 and 1 also shorten pauses somewhat.

```bash
curl --silent http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' \
  -d '{"text": "Take it slowly.", "controls": {"rate": 1, "pause": 3}, "format": "wav"}'
```

`GET /controls` lists the sliders of the loaded model. `segment_controls` sets
them per segment of a list `text`.

### Output processing and streaming

Audio is synthesized at 24 kHz. By default, non-streaming `/predict` requests
trim quiet edges to approximately 250 ms of padding, shorten quiet pauses
longer than 2.5 seconds with a crossfade, and return 48 kHz audio using hybrid
MossFormer2_SR_48K enhancement. Set `trim_silence_padding_ms: null` to disable
edge trimming, or `mossformer2_postprocess: false` to disable both enhancement
and pause shortening. Ogg/Opus files always use a 48 kHz playback clock. The
enhancer's approximately 420 MiB of weights are downloaded on first use; expect
a slower first request.

For server-sent audio chunks, send the request to `POST /stream`. The default
`format` is `"pcm16"`: the events hold the
decoded audio itself, raw signed 16-bit little-endian mono PCM at the engine's
sample rate (base64 in `audio_b64`, whole samples per event, no codec delay;
`bitrate` is ignored). That is 24 kHz for TontaubeV1.1 and 48 kHz for Flash
(24 kHz when its server runs with `--rate 24000`), and every PCM event names it
in `sample_rate`. Every audio event (any format) also names the model that speaks
the stream in `model` (`TontaubeV1.1-turbo`, `TontaubeV1.1` or `TontaubeV1.1 Flash`).
`"format": "mp3"` sends MP3 chunks, which delay the sound by the codec's own delay
(about 46 ms at 24 kHz, encoder 576 plus decoder 529 samples), and
`"format": "opus"` sends the framed Opus of `/ws/stream` (a little-endian uint16
frame count, then each 20 ms frame as a uint16 length and its bytes; `bitrate`
applies; the server needs libopus, else the request gets a 422). This holds for
TontaubeV1.1 and Flash alike. Each event is `{"index", "audio_b64", "done": false}`
(PCM events also hold `"sample_rate"`) and the last is `{"done": true}`. For MP3 send
`"format": "mp3"`. `/predict` does not accept `pcm16`.
`WS /ws/stream` returns framed Opus audio from the 24 kHz synthesis stream.
Streaming does not apply pause shortening or MossFormer2; omit
`mossformer2_postprocess` or set it to `false` for streaming. Streaming always
uses VibeVoice. The `bitrate` and `priority` fields apply to every streaming
route; `vllm_priority` is limited to non-streaming `/predict` calls. An explicit
`format` must match the transport (`pcm16`, `mp3` or `opus` for SSE, `opus` for WebSocket), or it
may be omitted (`wav` is refused on `/stream`). `max_new_tokens` is the total per-chunk CB0 budget, including
the initial silence token and any early streaming prefix, and accepts 50–400.
`streaming_initial_seconds` controls the first buffered audio chunk. It accepts
0.4–6.0 seconds in 0.4-second increments. Increasing it raises time to first
audio but gives playback more headroom; if a custom `max_new_tokens` value is
too small for it, the request is rejected explicitly.

Omitted, it is 2.8 seconds, which can let playback pause on slower machines;
the first stream logs a warning about this. With `STREAM_CALIBRATION=1` the
server measures the machine at startup (about 6 s on a GTX 1070 Ti, 20 s on a
desktop CPU) and chooses the value per stream from the length of its first
segments. Below about four times real time, long first segments still pause.

`quality_guard` (boolean, default `true`, `/stream` and `/ws/stream` on the GPU) switches the CB0-CTC guard of one request.
`true` is the server's configured behaviour (`CB0_CTC_GUARD`, English text, checkpoint present): a segment whose
recognised text is too far from the text is generated again, up to the configured number of retries. `false` skips the
guard and its retries for that request only. The CPU server has no guard: it accepts the field and ignores it.
`/predict` refuses it (status 422, `quality_guard_stream_only`).

### TontaubeV1.1 Turbo

TontaubeV1.1 Turbo (`"model": "TontaubeV1.1-turbo"`) is a second model made for a short
time to first audio. Turbo replaces the three acoustic codebook
models and the codec round trip: for every 80 ms code frame it reads the CB0
code and the CB0 model's hidden state at that token and produces VibeVoice
latents directly, so the first latent exists three CB0 tokens after the prompt
and audio leaves the server in 0.13-second steps instead of whole segments.

Serve Turbo on a GPU with one command; the server downloads everything it needs (the Turbo package from
[TontaubeV1.1-Turbo](https://huggingface.co/TontaubeAI/TontaubeV1.1-Turbo) and CB0 from TontaubeV1.1-int4,
about 2.5 GB more than the default model's download), and every route speaks with Turbo:

```bash
tontaube serve --model turbo
```

The routes on Turbo:

- `/stream` and `/ws/stream` stream it (see below).
- `/predict` collects its stream into one response, with the same request and response as for TontaubeV1.1 (the
  quick-start `curl` works unchanged); it takes Turbo's `start_mode` and `first_segment`. Fields Turbo cannot honour
  there get a 422 with a code: `include_timestamps` (`timestamps_unsupported_turbo`), `prefix_text` /
  `prefix_tokens` (`model_prefix_unsupported`), `voice_tokens` without `voice_latents`
  (`model_voice_tokens_unsupported`), `mossformer2_postprocess`, `vibevoice_postprocess: false` and
  `vllm_priority` (`turbo_unsupported_field`).
- `/v1/audio/speech` speaks with Turbo for OpenAI's model names (`tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`, ...), any
  other name and no `model`; `"model": "TontaubeV1.1"` gets a 400 saying that the server serves Turbo.
- `/encode_voice` and requests that name `"model": "TontaubeV1.1"` get a 422 with the code `model_not_loaded`.

Advanced: Turbo next to the base model. A server started with `STREAM_MODEL_PATH` naming a local copy of the
Turbo package loads both (lite backend on a GPU, with VibeVoice):

```bash
hf download TontaubeAI/TontaubeV1.1-Turbo --local-dir ~/tontaube-turbo
STREAM_MODEL_PATH=~/tontaube-turbo tontaube serve
```

There `/stream` and `/ws/stream` use Turbo when `model` is omitted (a request with a prefix, or with
`voice_tokens` but no `voice_latents`, which Turbo does not take, keeps the base model), and
`"model": "TontaubeV1.1"` selects the base model. `/predict` and `/v1/audio/speech` use the base model unless the
request names `"model": "TontaubeV1.1-turbo"`. A server without Turbo uses `TontaubeV1.1` everywhere.

What differs from the default model when Turbo speaks:

- The voice reference must be audio (`voice_audio_b64`, `voice_path`, or the
  default voice), or `voice_tokens` together with their `voice_latents` from
  `/encode_voice` (the tokens' first two rows, cut with the latents); its first
  10 seconds are used. `voice_tokens` alone and `prefix_text` /
  `prefix_tokens` are rejected with a coded 422. The encoded
  reference and the model's state over it are cached per voice (the 32 most
  recent, up to 16 MiB of GPU memory each), so only the first request with a
  voice pays for encoding it.
- The first text segment is sent to the model token by token while the CB0
  model generates it, with a single CB0 attempt (its audio is already playing
  when the checks could ask for another). Later segments keep all checks and
  retries and are generated ahead of the audio.
- `streaming_initial_seconds`, when sent, sets the first chunk as usual;
  omitted, the first chunk is one latent frame (0.13 seconds).
- The stream starts `STREAM_MODEL_LEAD_MS` (5 ms) before its first sound, so
  the first bytes a client receives are the start of the speech
  (`STREAM_LEAD_TRIM_PADDING_MS` is the default model's setting and does not
  apply).
- Verbalization works as with the base model: `"verbalizer": "rules"` (the rule
  verbalizer Flash uses) or `"contextual"` (the model verbalizer, `ENABLE_VERBALIZATION=1`),
  English only, off by default; later segments are verbalized while earlier ones play.
- `start_mode` chooses how the generation starts, which decides the time to
  the first sound. Omitted, the server's `STREAM_MODEL_START_MODE` applies.

  | `start_mode` | What happens | Speech |
  |---|---|---|
  | `natural` (default) | The CB0 model begins with its own lead silence: 0.2 to 0.85 seconds of generated audio before the first sound, one step per 80 ms, the length a matter of sampling | The model's own |
  | `fast` | The prompt ends without lead silence; the first sound is 0.2 seconds into the generated audio | Started this way the model pauses less (about 8 % shorter speech), so the mode sets the slider `pause` to 3. On the default voice that brought length and pauses back to those of `natural`; on two other voices measured the speech came out 7 to 10 % longer than `natural`, with more pauses |

  `fast` owns the slider it sets: a request that sets `pause` to another
  value in `controls` or `segment_controls`, sends its sliders as a token
  string, or sets `use_system_tag` to false is refused with status 422 and the
  code `start_mode_conflict` (an error message on `/ws/stream`); other sliders
  stay free. `start_mode` with the default model, and
  `fast` on a server whose CB0 model has no `pause` slider, give the code
  `start_mode_unsupported`.
- `first_segment` (`full` or `short`; omitted, the server's
  `STREAM_MODEL_FIRST_SEGMENT`: `short` under the GPU serving profile below,
  `full` with `STREAM_MODEL_TIER=off`) chooses the first text segment
  in start mode `fast`. The model reads a segment's whole text
  window before its first sound, so with `full` (the splitter's first piece of
  up to 350 characters, plus 50 characters of the next as lookahead) a long
  text starts later than a short one, the more so the slower the machine.
  `short` cuts that piece at its last sentence end, else its last comma,
  semicolon or colon, that leaves a first piece of 50 to
  `STREAM_MODEL_FIRST_SEGMENT_CHARS` characters and a rest of at least 50
  (never inside a number, after an abbreviation or on a one- or two-word
  sentence; without one, at the first such mark that leaves at most twice
  that many; without that either, the piece stays whole), gives that first
  window no lookahead when it ends a sentence and otherwise
  `STREAM_MODEL_FIRST_LOOKAHEAD_CHARS` of the next piece (without it, the
  model sometimes paused for a second at the comma), and cuts the rest
  of the piece so each following piece is at most
  `STREAM_MODEL_FIRST_SEGMENT_GROWTH` times the text before it: a piece is
  generated while the ones before it play, so a short first piece followed by
  a long one could leave a gap on a slow machine. The pieces after the
  splitter's first are unchanged. `natural` always keeps the full first
  segment; `short` with `start_mode` `natural` gives the code
  `start_mode_conflict`, `first_segment` with the default model the code
  `first_segment_unsupported`.
- The acoustic sampling options (`acoustic_temperature`, `acoustic_top_k`) do
  not apply.

| Variable | Purpose |
|---|---|
| `STREAM_MODEL_PATH` | Folder of Turbo (`adapter/`, `sampler.json`; the Hugging Face repo `TontaubeAI/TontaubeV1.1-Turbo` downloaded as it is); unset, the model is not loaded and requests naming it get a 422 |
| `STREAM_MODEL_QUANT` | `bf16` (default), a plan string as for `LITE_QUANT`, or a file of pre-quantized layers |
| `STREAM_MODEL_MAX_STREAMS` | Streams the model holds state for; defaults to `MAX_INFLIGHT_REQUESTS` |
| `STREAM_MODEL_BATCH` | Largest number of streams advanced in one step; defaults to `8` (at most `STREAM_MODEL_MAX_STREAMS`) |
| `STREAM_MODEL_PROMPT_SECONDS` | Seconds of the voice reference the model reads; defaults to `10` |
| `STREAM_MODEL_FIRST_LATENTS` | Latent frames in the first chunk when the request sets no `streaming_initial_seconds`; defaults to `1` |
| `STREAM_MODEL_LEAD_MS` | Silence kept before a stream's first sound; defaults to `5` (`0` keeps none). `STREAM_LEAD_TRIM=0` sends the whole lead |
| `STREAM_MODEL_START_MODE` | Start mode of requests that send no `start_mode`: `natural` (default) or `fast` |
| `STREAM_MODEL_FIRST_SEGMENT` | First text segment of requests that send no `first_segment`: `full` or `short` (the GPU serving profile's default; `full` without the profile); `short` applies in start mode `fast` only |
| `STREAM_MODEL_FIRST_SEGMENT_CHARS` | With `short`: the longest first piece in characters; defaults to `110` |
| `STREAM_MODEL_FIRST_SEGMENT_GROWTH` | With `short`: each piece cut from the rest of the splitter's first piece is at most this many times the text before it; defaults to `2`; `0` cuts the first piece only |
| `STREAM_MODEL_FIRST_LOOKAHEAD_CHARS` | With `short`: characters of the next piece in a first window that ends mid-sentence (one that ends a sentence has none); defaults to `50` (as every other window); `0` leaves the next piece out always |
| `STREAM_MODEL_LEAD_CACHE` | Keep each voice's lead latents and the decoder state after them from its first request in start mode `fast`, so later requests neither generate nor decode them; defaults to `1` |
| `STREAM_MODEL_SEGMENT_RESET` | Every text segment after the first starts a new adapter stream (voice prompt prefix, frame counter, code sums and fed-back latent start again; noise on the global latent index and the decoder stream go on) at the code frame ceil(b / 5) * 5, b the codes before the segment; the old stream first runs to that frame. Keeps the model's level and timbre steady over long requests. Defaults to `1`; `0`: one adapter stream per request |
| `STREAM_MODEL_GRAPH_DECODE` | Decode the model's latents with CUDA graphs of the VibeVoice decoder on their own thread; defaults to `1`, `0` uses the shared decode engine |
| `STREAM_MODEL_PROMPT_GRAPHS` | Keep the CB0 model's state over the voice prompt per voice and run the rest of each prompt as a CUDA graph; defaults to `1` |
| `STREAM_MODEL_PROMPT_BUCKETS` | Prompt lengths (tokens after the voice block) of those graphs, a comma list; defaults to `64,128,192,256,320,384,448,512,640,768,896,1024` |
| `STREAM_MODEL_PROMPT_RULE` | At startup, measure each bucket's graph and the plain prefill of a prompt that fills it; each prompt then runs the cheapest (the log line shows the rule); defaults to `0` |
| `STREAM_MODEL_PROMPT_FLASH` | The attention of those prompt graphs as variable-length flash attention (one fused kernel per layer) instead of a masked attention that runs as about twenty fp32 kernels per layer; same result within bf16 rounding; defaults to `0` |
| `STREAM_MODEL_SAMPLE_GRAPHS` | Sample CB0 tokens inside the decode CUDA graphs (all CB0 requests of the server; same tokens per seed); defaults to `1` |
| `STREAM_MODEL_STEP_AHEAD` | With `STREAM_MODEL_SAMPLE_GRAPHS`: queue each CB0 step on the GPU before the previous one is read back, so the GPU does not wait for the host between tokens (same tokens and states); defaults to `0` |
| `STREAM_MODEL_HIGH_PRIORITY` | Run the model's adapter and decoder on high-priority CUDA streams, ahead of the CB0 engine's kernels where both wait for the GPU (the same kernels and audio); `1` under the GPU serving profile, `0` without it |
| `STREAM_MODEL_FLOW_STEPS` | Number of steps the flow head takes per latent; the GPU serving profile sets `16` (unless the package's `sampler.json` takes 16 or fewer or declares `"steps_fixed": true`); unset (`STREAM_MODEL_TIER=off`) keeps the package's `sampler.json` (24). Only the count changes (solver, churn, noise scale, renoise stay); the time embeddings, noise buffers and the flow head's CUDA graph are built for it. 16 gives the same measured quality as 24, 12 nearly; costs 1.77 / 1.35 ms per latent against 2.61 ms (A10G, batch 1) |
| `STREAM_MODEL_MAX_VOICES` | Voices whose GPU caches Turbo keeps (the adapter's prefix KV of the voice prompt and the CB0 voice block of the prompt graphs, about 30 MiB per voice); the least recently used is dropped and encoded again on its next request. Defaults to `32`; a bound for small GPUs |
| `STREAM_MODEL_ONLY` | Load only what Turbo uses (the CB0 model, DualCodec's encoder and W2V-BERT for voice references, VibeVoice, the CB0-CTC guard): no CB1-CB3, no VibeVoice adapter or default voice prompt of the default model, DualCodec's decoder in host memory; about 0.8 GiB less GPU memory. Requests that name the default model, and `/encode_voice`, are refused with status 422 and the code `model_not_loaded` (an error message on `/ws/stream`); every other request goes to Turbo (`/predict` collects its stream, `/v1/audio/speech` maps OpenAI's model names to it). Needs `STREAM_MODEL_PATH`; defaults to `0` |
| `STREAM_MODEL_VOICE_EMPTY_CACHE` | When a new voice reference is encoded, hand the GPU memory cached by the process back to the driver (`torch.cuda.empty_cache`) before the encode, between its DualCodec and VibeVoice parts and after it, so their transients do not add up and none of it stays cached (A10G, Turbo only: a new voice's peak 3560 MiB instead of 3722 MiB with a release after the encode alone); for GPUs with little memory, three synchronisations per new voice. Defaults to `0` |

Turbo is made for the full-precision CB0 model. The 4-bit
CB0 bundle (`TontaubeV1.1-int4`, the lite default) was measured with it and
is what every tier below runs; `LITE_QUANT=bf16` with a full-precision
`MODEL_PATH` serves the full-precision CB0 model.

#### GPU tiers: what a server with Turbo sets by itself

With `STREAM_MODEL_PATH` set (lite backend, CUDA GPU), the server picks a tier
from the GPU's total memory and compute capability when it starts and sets the
variables of that tier and three release defaults. A variable you set yourself
always wins (unset and blank count as not set). The log starts with one block,
`GPU serving profile: tier ...`, that lists every setting and where it came
from. Without `STREAM_MODEL_PATH` (the default model alone) nothing of this
applies. `STREAM_MODEL_TIER=off` turns it all off: every variable at its own
default.

Which tier you get (memory as CUDA reports it, a little below the label):

- `full`: 11.5 GiB or more and compute capability 8.0 or higher (a 12 GB or
  larger RTX 30/40 card, A10G, L4, A100).
- `8gb`: 7.0 GiB or more (8 to 11 GB cards, and larger cards below compute
  capability 8.0, such as GTX 1080 Ti, RTX 2080 Ti, GTX 1070 Ti).
- `6gb`: 5.5 GiB or more (6 GB cards).
- `4gb`: 3.75 GiB or more (4 GB cards). This tier serves Turbo
  only, as `--model turbo` does: requests for `TontaubeV1.1` and `/encode_voice`
  get a 422 with the code `model_not_loaded`.
- Less memory, or compute capability below 6.0: the server refuses to start
  and says why. `STREAM_MODEL_TIER=full|8gb|6gb|4gb` forces a tier on any GPU
  (also to try one that the rule refuses).

What each tier sets (empty: the variable's own default):

| Variable | `full` | `8gb` | `6gb` | `4gb` |
|---|---|---|---|---|
| `STREAM_MODEL_FIRST_SEGMENT` | `short` | `short` | `short` | `short` |
| `STREAM_MODEL_FLOW_STEPS` | `16` | `16` | `16` | `16` |
| `STREAM_MODEL_HIGH_PRIORITY` | `1` | `1` | `1` | `1` |
| `TTS_CAPACITY_PROFILE` | `low-vram` | `low-vram` | `minimal` | `minimal` |
| `MAX_INFLIGHT_REQUESTS`, `STREAM_MODEL_BATCH` | | | `1`, `1` | `1`, `1` |
| `STREAM_MODEL_MAX_VOICES` | | `16` | `8` | `8` |
| `STREAM_MODEL_PROMPT_GRAPHS` | `1` | `1` | `1` from 6.5 GiB, else `0` (they cost about 0.6 GiB) | `0` |
| `LITE_DENSE_PREFILL` | `cb0` (2.8 GiB copy) | `transient` | `transient` | `transient` from 3.85 GiB (bf16 scratch) or 3.9 GiB (fp32 scratch, below compute capability 7.0), else `off` |
| `LITE_DENSE_PREFILL_TRANSPOSE` | | `1` below compute capability 7.0 | as `8gb` | as `8gb` |
| `STREAM_MODEL_QUANT` | (bf16 adapter) | the package's int4 adapter | int4 adapter | int4 adapter |
| `STREAM_MODEL_ONLY`, `LITE_VIBEVOICE_ENCODER_OFFLOAD`, `STREAM_MODEL_VOICE_EMPTY_CACHE` | | | | `1`, `1`, `1` |

`LITE_DENSE_PREFILL_DTYPE` stays `auto` (fp32 below compute capability 7.0,
bf16 from 7.0) and `LITE_FMA_KERNELS` stays `auto` (kernels without tensor
cores below 7.0). The CB0-CB3 weights are the int4 bundle (`LITE_QUANT=auto`
with `TontaubeV1.1-int4`); the log says which weights it found.

The int4 adapter is a file of pre-quantized layers belonging to one package.
The server looks for it inside the package as `adapter_int4.safetensors`, then
next to the package folder as `<package folder name>_int4.safetensors` (for
a folder `turbo_adapter`: `turbo_adapter_int4.safetensors`), and uses it unless its
metadata names another package (the Hugging Face download has no such entry, so it works in any folder). Without it, the `8gb` tier (and any GPU of 7 GiB
or more) falls back to the bf16 adapter, about 0.65 GiB more, and says so; the
`6gb` and `4gb` tiers refuse to start with the path to put it at
(`STREAM_MODEL_QUANT=bf16` forces the bf16 adapter).

| Variable | Purpose |
|---|---|
| `STREAM_MODEL_TIER` | `auto` (default: the rule above), `full`, `8gb`, `6gb`, `4gb` (that tier on any GPU), or `off` (no tier and no release defaults: every variable at its own default) |

#### Turbo next to Flash and the OpenAI route

- `TTS_MODEL=flash` servers (TontaubeV1.1 Flash) read none of Turbo's fields: `model`, `start_mode` and
  `first_segment` are refused with status 422, like the other TontaubeV1.1 fields. `format: "pcm16"` works on their
  `POST /stream` at the Flash engine's own rate (48 kHz by default), named in every event's `sample_rate`.
- `POST /v1/audio/speech` with `"model": "TontaubeV1.1-turbo"` generates with Turbo. Any other model name
  (OpenAI's `tts-1` and the like) or none selects the model the server serves: Turbo on a server that serves only
  Turbo (`--model turbo` on the GPU or the CPU, `STREAM_MODEL_ONLY=1`), else the default model. A Tontaube model
  name the server did not load gets a 400 saying so.

#### Turbo on the CPU

`tontaube serve --model turbo --device cpu|gpu` (`TTS_MODEL=turbo`, `LITE_DEVICE=cpu|cuda`; without `--device`: the GPU
when there is one) serves Turbo alone, with no base model next to it. `--device cpu` is the CPU server described here;
a short example is in the [quick start](#tontaubev11-turbo-on-the-cpu).

- **GPU:** the same as `STREAM_MODEL_ONLY=1` with `STREAM_MODEL_PATH`: the server downloads the Turbo package from
  Hugging Face (without its `cpu/` folder) unless `STREAM_MODEL_PATH` names a local copy, and CB0 as usual.
- **CPU (Linux x86-64 with AVX2, FMA and F16C; the server says so and does not start without them):** Turbo's native engine (`turbo/`, C++, called through `ctypes`; built
  with `g++` on first use unless a prebuilt library fits). No codebook models, no vLLM, and it does not use PyTorch. The weights are the
  `cpu/` folder of the Turbo repo (`STREAM_MODEL_PATH` names a local copy of the repo or of its `cpu/` folder) and Flash's
  decoder (`FLASH_MODEL_PATH` for a local copy of TontaubeV1.1-Flash). `TTS_MODEL=v1.1` with `LITE_DEVICE=cpu` and
  `STREAM_MODEL_PATH` is refused at start with a message naming this command.

| Variable | Meaning |
|---|---|
| `STREAM_MODEL_CPU_THREADS` | CPU: threads of CB0, the adapter and the decoder, `cb0,adapter,decoder`, each at least 1, per engine. Default `6,2,4` on 8 or more physical cores (the cores of the process's CPU set, at most a container's quota), else `max(2, P - 1 - D),1,D` with `D` = 2 from 6 cores, else 1. Threads are not pinned |
| `STREAM_MODEL_ENGINES` | CPU: engines, each serving one request at a time; defaults to `1`. More than one share the default threads equally (one engine already runs at about real time) |
| `STREAM_MODEL_CPU_QUEUE` | CPU: requests that may wait for a free engine; the next one gets status 503 (`engine_busy`). Defaults to `8` |
| `STREAM_MODEL_UPSAMPLER` | `1` loads the optional 48 kHz upsampler (AP-BWE, Flash's `web/bwe.bin`, 32 MB; CPU and GPU). Off by default; a request for `sample_rate: 48000` is then refused (`upsampler_unavailable`). GPU: `STREAM_MODEL_UPSAMPLER_GRAPH=0` without the CUDA graph, `STREAM_MODEL_UPSAMPLER_FP16=1` for fp16 matrix products (default fp32) |
| `STREAM_MODEL_SAMPLE_RATE` | Sample rate of Turbo streams that name none: `24000` (default) or `48000` (which also loads the upsampler) |
| `STREAM_MODEL_FIRST_SEGMENT` | As on the GPU; the CPU server defaults to `short` too (start mode `fast` only) |

Request fields on the CPU server (`/stream`, `/ws/stream`, `/predict`, `/v1/audio/speech`): `text`, `seed`, `language`,
`tag`, `start_mode` (`natural`, `fast`), `first_segment`, `format`, `bitrate`, `priority`, `verbalizer` / `use_verbalization`
(`"rules"`, `"off"`; default `"off"`), `trim_silence_padding_ms` (`/predict`), `model` (omitted or `TontaubeV1.1-turbo`; on
`/v1/audio/speech` also OpenAI's names), and
the `sample_rate` (`24000`, `48000`; streaming routes), and `quality_guard` (accepted and ignored, see below). `/predict` collects the stream. Streams are PCM, Opus or MP3 at
24 kHz (48 kHz with the upsampler and `sample_rate: 48000`) in whole 20 ms frames, named in every event's `sample_rate`. Style sliders (`controls`, for the
whole request) and a voice given as `voice_tokens` with its `voice_latents` work as on the GPU. The preset voices work too:
`voice_path` of a preset's sample file (`"samples/Juri.mp3"`) and, on `/v1/audio/speech`, `voice: "<name>"` (an unknown name
keeps the default voice, as on the GPU). Without a voice the default voice (Marcus) speaks.

Refused with status 422 and a `code`: `voice_audio_b64`, `segment_controls` and `/encode_voice` (`cpu_not_yet`: cloning
from audio and per-segment sliders are planned); a `voice_path` that is not the sample file of a preset
(`voice_path_not_preset_cpu`: the CPU server takes its preset voices and `voice_tokens` with `voice_latents` only); `include_timestamps` (`timestamps_unsupported_cpu`); sampling and token controls of the base model and prefixes
(`cpu_unsupported_field`); `verbalizer: "contextual"` (`verbalizer_unavailable`); `sample_rate: 48000`
(`upsampler_unavailable`, without `STREAM_MODEL_UPSAMPLER=1`); `model: "TontaubeV1.1"` (`model_not_loaded`). `sample_rate` on
`/predict` is `sample_rate_stream_only`.

Request field `quality_guard` (boolean, default `true`): on the GPU it switches the CB0-CTC guard of one request (see
above); the CPU server has no guard, so it takes the field and ignores either value.

Differences from the GPU: a seed gives another take than on the GPU (other random generators); the first fast
request of a voice differs from later ones (the lead is recorded once); one attempt per text segment (the CB0-CTC guard is off on the CPU, so no retries; `quality_guard` is accepted and ignored there);
no word timestamps; a text in segments is spoken as one text, one segment per line; the CPU needs about one real-time
second per second of audio on an 8-core desktop CPU, so a long text may pause on slower ones.

Speed hints, from our own measurements (not requirements, and no minimum CPU is stated; the tables, the method and
every number are in [BENCHMARKS.md](https://github.com/craitech/tontaube/blob/v1.4.2/BENCHMARKS.md#tontaubev11-turbo-on-the-cpu)):

- On an AMD Ryzen 7 5800X (8 cores, 16 threads, AVX2, no AVX-512) with the default threads, a request over HTTP at 24 kHz
  takes 0.80 to 0.96 seconds per second of audio, i.e. about 1.0 to 1.25 times real time. The first audio leaves after about
  0.8 to 1.0 s with `start_mode` `fast` and about 2.2 s with `natural`.
- A CPU with fewer cores or less memory bandwidth will be slower, and a stream that is slower than real time pauses between
  its pieces: then prefer a GPU. With one engine the CPU server answers one request at a
  time and queues the next ones (`STREAM_MODEL_CPU_QUEUE`).
- The same model on a GTX 1070 Ti (`--model turbo --device gpu`, `fast`, 24 kHz) runs at about 5 times real time with the
  first audio after 0.2 s; an RTX 5090 reaches 22 times real time ([BENCHMARKS.md](https://github.com/craitech/tontaube/blob/v1.4.2/BENCHMARKS.md#tontaubev11-turbo)).
- 48 kHz is optional (`STREAM_MODEL_UPSAMPLER=1` or `STREAM_MODEL_SAMPLE_RATE=48000`, then `"sample_rate": 48000` per request).
  It adds about 0.15 s to the first audio and about 0.03 more seconds per second of audio on the 5800X (fast mode, long text:
  0.93 to 0.96), and about 0.06 to 0.18 s of first audio on the 1070 Ti (about 0.2 s to 0.4 s) with the same speed to
  within 7 %. Without the upsampler nothing of it is loaded.
- The engine's threads are `cb0,adapter,decoder` (default `6,2,4` from 8 physical cores). Use
  `STREAM_MODEL_CPU_THREADS` to leave cores to other work on the machine, at the price of speed.

### OpenAI-compatible API

The server also answers OpenAI's text-to-speech API, so tools built for it
work with Tontaube unchanged; their base URL is `http://127.0.0.1:8080/v1`:

```bash
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'content-type: application/json' \
  -d '{"model": "tts-1", "input": "Hello from Tontaube.", "voice": "alloy"}' -o hello.mp3
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
with client.audio.speech.with_streaming_response.create(
        model="tts-1", voice="alloy", input="Hello from Tontaube.") as response:
    response.stream_to_file("hello.mp3")
```

`POST /v1/audio/speech` takes `model` (any name, or none: OpenAI's names select the served model), `input`, `voice`,
`response_format` and `speed` (1.0 only). The formats are `mp3` (default),
`opus`, `wav` and `pcm` (16-bit mono at 24 kHz, as in OpenAI's API), plus
`aac` and `flac` where FFmpeg is installed; `mp3`, `opus` and `pcm` stream as
they are made. TontaubeV1.1 uses the voice of that name where there is one and
its default voice otherwise; Flash has one voice. `GET /v1/models` lists the
served model. With an API key required, the key also works as
`Authorization: Bearer <key>`. Errors come in OpenAI's format.

### Word and character timestamps

Set `include_timestamps: true` on an English `/predict` request to get the time
of every spoken word and letter. Other languages are refused with status 422
(`timestamps_unsupported_language`), as are servers without the CB0-CTC
recogniser (`timestamps_unavailable`) and the streaming routes
(`timestamps_not_streamable`). The response then carries:

```json
"timestamps": {
  "text": "Hello, it's me.",
  "words": [{"text": "Hello,", "start": 0.12, "end": 0.48, "char_start": 0, "char_end": 6, "confidence": 0.93}, ...],
  "characters": [{"char": "H", "index": 0, "start": 0.12, "end": 0.18}, ...]
}
```

`text` is what the model read (after verbalization and text cleaning), so it can
differ from the request; `char_start`, `char_end` and `index` point into it.
Times are seconds on the returned audio. A word that could not be aligned has
`null` times and confidence 0. On test generations, word edges next to a pause
were on average within 10 ms (starts) and 50 ms (ends) of the audible speech,
at most 80 ms.

### Continuing from your own audio

To continue or regenerate from a point inside audio you already have, send
`prefix_text` (the text spoken up to the cut) and `prefix_tokens` (every
codebook row of that audio's codes up to the cut frame, for example the
`codebook_tokens` of an earlier `/predict` response). The server returns only
the continuation, faded in over its first 10 ms. Keep your audio up to sample
`cut_frame × 1920` (24 kHz, counted from the start of the codes' audio), fade its
last 10 ms out, and append the
continuation; `tontaube/splice.py` does this:

```python
from tontaube.splice import cut_sample, splice_continuation

kept = my_audio[:cut_sample(cut_frame, sample_rate=24000)]
joined = splice_continuation(kept, continuation_audio, sample_rate=24000)
```

## Configuration

The main runtime settings are environment variables:

| Variable | Purpose |
|---|---|
| `TTS_MODEL` | `v1.1` (default), `flash` ([TontaubeV1.1 Flash](https://github.com/craitech/tontaube/blob/v1.4.2/flash/README.md#server)) or `turbo` ([TontaubeV1.1 Turbo alone](#turbo-on-the-cpu), on the GPU or the CPU); `tontaube serve --model` sets it |
| `FLASH_MODEL_PATH` | Optional local copy of the TontaubeV1.1 Flash weights, laid out as on Hugging Face |
| `FLASH_ENGINES` | TontaubeV1.1 Flash: requests answered at once; by default up to 64 on the GPU and one on the CPU |
| `FLASH_SAMPLE_RATE` | TontaubeV1.1 Flash: `48000` (default) or `24000`, which is faster; `tontaube serve --rate` sets it |
| `TTS_BACKEND` | `lite` (default: the 4-bit model, GPU or CPU) or `vllm` (full precision) |
| `TONTAUBE_TORCH_VARIANT` | PyTorch build check at start: `auto` (default), `default` (skip the check), or `cu126` (CUDA 12.6 build for older GPUs) |
| `TTS_MODEL_REPO_ID` | HF repository containing `cb0/` through `cb3/`; defaults to `TontaubeAI/TontaubeV1.1-int4` (`TontaubeAI/TontaubeV1.1` with vLLM) |
| `TTS_MODEL_REVISION` | HF model revision; defaults to `v1.1.1` |
| `CB0_MODEL_PATH` ... `CB3_MODEL_PATH` | Optional per-codebook local-directory overrides |
| `MODEL_PATH` | Optional local root containing `cb0/` through `cb3/` |
| `DUALCODEC_MODEL_PATH` | Optional local DualCodec snapshot override |
| `DUALCODEC_MODEL_REPO_ID`, `DUALCODEC_MODEL_REVISION` | Optional DualCodec Hub source overrides |
| `W2VBERT_MODEL_PATH` | Optional local W2V-BERT model override |
| `W2VBERT_MODEL_REPO_ID`, `W2VBERT_MODEL_REVISION` | Optional W2V-BERT Hub source overrides |
| `VIBEVOICE_MODEL_PATH` | Optional local prepared VibeVoice acoustic-model override |
| `VIBEVOICE_MODEL_REPO_ID`, `VIBEVOICE_MODEL_REVISION` | Optional VibeVoice Hub source overrides |
| `MOSSFORMER2_SR_MODEL_PATH` | Optional local directory containing the two MossFormer2_SR_48K checkpoints |
| `MOSSFORMER2_SR_REPO_ID`, `MOSSFORMER2_SR_REVISION` | Optional MossFormer2_SR_48K Hub source overrides |
| `TONTAUBE_CACHE_DIR` | Cache for derived Tontaube runtime artifacts; defaults to `~/.cache/tontaube` |
| `VOICE_PATH` | Inference-server folder used for server-side `voice_path` requests and relative `DEFAULT_VOICE` overrides |
| `DEFAULT_VOICE` | Audio reference used when none is supplied; defaults to bundled `samples/Marcus.mp3`, or accepts a path relative to `VOICE_PATH` or an absolute path |
| `VOICE_REF_LEVEL_WINDOW` | Speech-level range for voice references in dB; defaults to `-26,-14`, `off` disables it |
| `REQUIRE_API_KEY` | Require an `x-api-key` header; defaults to `0` |
| `TTS_API_KEY` | Shared secret used when authentication is enabled |
| `TTS_CORS_ORIGINS` | Comma-separated browser origins allowed to call the API; defaults to the local UI on port 3000 |
| `ENABLE_STREAMING` | Enable SSE and WebSocket routes; defaults to `1` |
| `STREAM_CALIBRATION` | Measure the machine at startup and choose `streaming_initial_seconds` per stream when a request omits it; defaults to `0` (2.8 seconds) |
| `STREAM_CALIBRATION_WARNING` | Log a warning on the first stream while calibration is off; defaults to `1` |
| `STREAM_AUTO_MIN_INITIAL_SECONDS` | Smallest start buffer the server chooses; defaults to `2.8`, lower values let short or fast streams start sooner |
| `STREAM_CALIBRATION_MARGIN` | Factor on the measured generation times when choosing the start buffer; defaults to `1.25` |
| `ENABLE_VIBEVOICE` | Load VibeVoice for output re-encoding and streaming; defaults to `1` |
| `TTS_UI_HOST` | Bind address for the standalone UI-only server; defaults to `127.0.0.1` |
| `TTS_UI_PORT` | Port for the standalone UI-only server; defaults to `3000` |
| `TTS_UI_VOICE_PATH` | Local sample-voice root served by the UI; defaults to the repository's `voices/` folder |
| `TTS_HOST` | HTTP bind address; defaults to `127.0.0.1` (`0.0.0.0` in Docker) |
| `TTS_PORT` | HTTP port; defaults to `8080` (`PORT` remains a fallback) |
| `TTS_LOG_LEVEL` | Runtime log level; defaults to `INFO`, use `DEBUG` for token and decoding diagnostics |
| `ENABLE_VERBALIZATION` | Load the optional English verbalizer; defaults to `0` |
| `VERBALIZATION_MODEL_REPO_ID` | HF verbalizer repository; defaults to `TontaubeAI/TontaubeV1-Verbalizer` |
| `VERBALIZATION_MODEL_REVISION` | HF verbalizer revision; defaults to `v1.1.0` |
| `VERBALIZATION_MODEL_PATH` | Optional local verbalizer-directory override |
| `VERBALIZER_DRAFT` | `0` decodes the verbalizer one token at a time instead of verifying drafted blocks; defaults to `1` |
| `VERBALIZER_HOST`, `VERBALIZER_PORT` | Bind address and port of `tontaube verbalize --serve`; default to `127.0.0.1` and `8081` |
| `TTS_CAPACITY_PROFILE` | `minimal`, `low-vram` (default with lite), `balanced` (default with vLLM), or `high-throughput` |
| `MAX_NUM_SEQS_PER_CB` | Four comma-separated active-sequence limits |
| `MAX_INFLIGHT_REQUESTS` | End-to-end request limit; defaults to twice the CB0 active-sequence limit |

To enable API-key authentication, provide both settings:

```bash
docker run --rm --gpus all --ipc=host \
  -p 127.0.0.1:8080:8080 \
  -v /absolute/path/to/tontaube-models:/srv/models:ro \
  -e MODEL_PATH=/srv/models \
  -e REQUIRE_API_KEY=1 \
  -e TTS_API_KEY="replace-with-a-secret" \
  tontaube:1.4.2
```

To enable the model verbalizer, set `ENABLE_VERBALIZATION=1`. It must resolve and
load successfully at startup, and individual requests must also set
`"verbalizer": "contextual"` (or the legacy `"use_verbalization": true`). Such a
request returns an explicit error when the verbalizer is unavailable or the
requested language is not English. When verbalization is disabled, the model is
not loaded. The rule verbalizer needs no server setting.

## Lite backend

The default backend runs all four codebook models in the API process with
weight-only 4-bit layers, CUDA graphs, and a paged KV cache. It loads in about
4 GiB of GPU memory and peaks at about 6.5 GiB (long texts, encoding a voice
reference for cloning, MossFormer2 enhancement); the optional verbalizer adds
about 2.5 GiB. It serves the same API as the vLLM backend.

| Variable | Purpose |
|---|---|
| `LITE_QUANT` | `auto` (default: the model folder's `int4/` bundle, else `bf16`), a bundle directory, or a plan string |
| `LITE_DEVICE` | `cuda` or `cpu`; defaults to the GPU when one is available |
| `LITE_CPU_THREADS` | Threads on the CPU; default one per physical core |
| `LITE_KV_TOKENS_PER_CB` | Paged KV pool per codebook in tokens; default `max_model_len * max_num_seqs` |
| `LITE_VIBEVOICE_ENCODER_OFFLOAD` | Keep VibeVoice's encoder (about 370 MiB with its int8 FFNs) in pinned host memory and copy each layer to the GPU for its own forward only, as W2V-BERT's layers are; the same weights and results. Turbo encodes only voice references with it; the default model re-encodes each segment's audio, so there it costs time per segment. Defaults to `0` |
| `LITE_FMA_KERNELS` | Decode kernels for GPUs without tensor cores: `auto` (default: on GPUs below compute capability 7.0, such as Pascal), `on` (every GPU), or `off` (never; the tensor-core kernels everywhere) |
| `LITE_DENSE_PREFILL` | Keep a bf16 copy of the quantized layers of these codebook models for calls with many rows (prompts), instead of expanding every matrix per call: the same values at cuBLAS speed for the memory of the copy (about 2.8 GiB for CB0). The copy also replaces the 4-bit kernel from the row count on where it measured faster on this GPU (CUDA-graph timing at load; 32, 64 or 65 rows on an A10G, never single-token steps); there the sums run in another order (bf16 rounding of the prompt states, so sampled tokens can differ). `off` (default), `cb0`, `all`, or a list such as `cb0,cb1`; the load log line of each model gives the size and those row counts. `transient` (alone, or in the list: `cb0,transient`) gives every model without a copy a transient one instead: each many-row call unpacks the layer into one scratch matrix per model, reused by every layer, and runs cuBLAS on it (graph-capturable, so prompt graphs use it too). Extra memory: the largest layer matrix in the scratch dtype (CB0: 48 MiB bf16, 96 MiB fp32). It runs every call above 64 rows and, from the row count on where it measured faster than the GEMV, fewer. With bf16 scratch the values are the copy's (above 64 rows the same bits as `off`); on an A10G the CB0 prompt prefill of 151 tokens takes 23 ms instead of 38 (the copy: 16 ms) |
| `LITE_DENSE_PREFILL_DTYPE` | Scratch dtype of `LITE_DENSE_PREFILL=transient`: `auto` (default: fp32 below compute capability 7.0, such as Pascal, which has no fast bf16 product (GTX 1070 Ti, CB0's 151-row prefill products: 170 ms instead of 263); bf16 from 7.0 on, the GPUs with tensor cores), `fp32` or `bf16`. fp32 does not round the weights to bf16 (as the 4-bit kernels), so its prompt states differ from `off` by that rounding; on an A10G fp32 is slower than `off` (no tensor cores for fp32) |
| `LITE_DENSE_PREFILL_TRANSPOSE` | `1`: the transient scratch holds the transposed matrix, so cuBLAS multiplies without a transposed operand (on an A10G in fp32 7 % faster at 151 rows, 32 % at 64); with a bf16 scratch the sums then run in another order than without the switch. Defaults to `0` |

To build your own bundle (for example int8), quantize the full-precision model
once on a GPU that can hold it (about 12 GiB), then serve the bundle with it:

```bash
uv run tontaube quantize --preset int8 --out ~/tontaube-int8
TTS_MODEL_REPO_ID=TontaubeAI/TontaubeV1.1 LITE_QUANT=~/tontaube-int8 uv run tontaube serve
```

A bundle records which weights it was quantized from, and the server refuses
to load it onto other weights. Plan strings such as `int8g128` (see
`tontaube/lite/plans.py`) are quantized at startup and also need the full-precision
model.

### CPU-only inference

On a Linux x86-64 machine without a GPU (or with `LITE_DEVICE=cpu`), the same
command runs the 4-bit model on the CPU. It needs AVX2, FMA, and F16C and a C++
compiler; the kernels in `tontaube/native/` are compiled on first start and cached in
`TONTAUBE_CACHE_DIR`. For a CPU-only server without PyTorch, use
[Turbo on the CPU](#turbo-on-the-cpu) (`tontaube serve --model turbo --device cpu`). Speed is bound by memory bandwidth: a 12-core desktop CPU
with dual-channel DDR4 synthesizes at about real time, so a long stream can
pause between chunks. MossFormer2 is off by default on the CPU. The verbalizer
needs a GPU; leave `ENABLE_VERBALIZATION` unset on a machine without one.

## vLLM backend

`TTS_BACKEND=vllm` serves the full-precision `TontaubeAI/TontaubeV1.1` with one
vLLM engine per codebook, for higher throughput on larger GPUs. It needs an
NVIDIA GPU with at least 24 GiB of VRAM for the `low-vram` or default `balanced`
profile, and at least 32 GiB for `high-throughput`. vLLM is not part of the
default environment; `--extra vllm` adds it (Linux only):

```bash
TTS_BACKEND=vllm TTS_CAPACITY_PROFILE=low-vram uv run --extra vllm tontaube serve
```

All per-codebook variables are ordered `cb0,cb1,cb2,cb3`:

| Profile | Active sequences (CB0--CB3) | End-to-end requests | GPU memory in GiB (CB0--CB3) | Batched tokens (CB0--CB3) |
|---|---|---|---|---|
| `low-vram` | 1, 4, 4, 4 | 2 | 4.500, 1.860, 1.420, 1.220 | 2,500, 8,000, 9,600, 12,000 |
| `balanced` | 3, 8, 8, 8 | 6 | 4.900, 2.470, 1.920, 1.590 | 7,500, 16,000, 19,200, 24,000 |
| `high-throughput` | 8, 20, 20, 20 | 16 | 6.954, 5.204, 3.728, 3.250 | 20,000, 40,000, 48,000, 60,000 |

`GPU_MEMORY_GIB_PER_CB`, `MAX_MODEL_LEN_PER_CB`, `MAX_NUM_SEQS_PER_CB`,
`MAX_NUM_BATCHED_TOKENS_PER_CB`, `MAX_INFLIGHT_REQUESTS`, and
`VERBALIZATION_GPU_MEMORY_GIB` override the profile. Keep each batched-token
budget equal to the context limit times the active-sequence limit, so every
active sequence fits in one prefill step, and leave memory unassigned for
DualCodec, VibeVoice, CUDA, and request-time tensors. The first clean-cache
start may use more memory while vLLM compiles kernels; lower the budgets if it
runs out of memory, and load-test custom values on the target GPU.

## Development

Install the repository with [uv](https://docs.astral.sh/uv/). The project
metadata includes a narrow compatibility override for an obsolete protobuf
constraint in AudioTools 0.7.2, which is pulled by DualCodec 0.4.2:

```bash
uv sync --frozen --python 3.12 --extra dev
```

This creates `.venv`; `uv sync` without `--extra dev` installs only the runtime
dependencies. With `--extra vllm` as well, the environment has vLLM and
registers the custom Tontaube architecture as a vLLM plugin in the API process
and its engine workers. A plain `pip install .[vllm]`
cannot resolve the mutually exclusive protobuf metadata published by vLLM
0.16.0 and AudioTools 0.7.2; the Docker build uses the same explicit override
through uv's pip-compatible installer.

Run the unit tests without writing cache files into the repository:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run pytest -q -p no:cacheprovider tests
```

## Limitations and responsible use

Autoregressive generation can omit, repeat, or alter text and can terminate
too early or too late. Reference conditioning may reproduce incidental
recording properties or imperfectly preserve identity. Quality varies by
language, speaker, style, and text domain. The optional verbalizer can
normalize incorrectly or alter wording. Audiobook generation may be more
reliable than conversational or agentic generation.

English and German are the primary languages. German phoneme realization can
be imperfect, and Spanish, French, Italian, Dutch, and Portuguese have not been
evaluated by native speakers; no comparative quality claims are made for those
languages.

Voice cloning can enable impersonation, fraud, non-consensual synthesis, and
misleading media. Obtain permission for reference voices and apply appropriate
authentication, rate limiting, disclosure, logging, and abuse-response
measures in deployed systems. Generated speech must not be treated as verified
identity or factual evidence.

The default unauthenticated server binds only to loopback and is intended for
local use. Before exposing it to a network, enable API-key authentication and
put it behind TLS and appropriate request/rate limits.

## Roadmap

We plan to publish fine-tuning code in a future release.

## Acknowledgements

Tontaube builds on [Qwen3](https://github.com/QwenLM/Qwen3),
[DualCodec](https://github.com/jiaqili3/DualCodec),
[VibeVoice](https://github.com/microsoft/VibeVoice), and
[AP-BWE](https://github.com/yxlu-0102/AP-BWE) (Ye-Xin Lu, MIT). Their respective licenses
and attribution requirements continue to apply.

## License

Except for the third-party components identified in
[`THIRD_PARTY_NOTICES`](https://github.com/craitech/tontaube/blob/v1.4.2/THIRD_PARTY_NOTICES), the inference source code in this
repository is licensed under the [Apache License 2.0](https://github.com/craitech/tontaube/blob/v1.4.2/LICENSE). The vendored
VibeVoice subset remains under its [MIT license](https://github.com/craitech/tontaube/blob/v1.4.2/VibeVoice/LICENSE).
The synthetic sample voices in `voices/` are released separately under the
[MIT License](https://github.com/craitech/tontaube/blob/v1.4.2/voices/LICENSE). The generated showcase audio in
`assets/showcase/` is provided as demonstration material and is not covered by
the Apache License 2.0.

The Apache License does not apply to model weights, tokenizer or codec weights
and data, configuration files distributed with those model artifacts, or other
separately distributed model artifacts. Tontaube-owned model materials are
licensed separately under the
[Tontaube Community Model License 1.0](https://huggingface.co/TontaubeAI/TontaubeV1.1/blob/v1.1.0/LICENSE);
third-party model artifacts remain subject to their respective licenses.
