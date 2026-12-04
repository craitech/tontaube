# Benchmarks

Speed numbers of the Tontaube models. This file holds TontaubeV1.1 Turbo, on a GPU and on a CPU; the numbers of TontaubeV1.1 are in
[README.md](README.md#serving-performance) ("Serving performance") and those of Flash in [flash/README.md](flash/README.md).

## TontaubeV1.1 Turbo

NVIDIA GeForce RTX 5090, torch 2.9.1+cu128, the GPU serving profile with its code defaults (CB0-CB3 as int4, prompt
graphs, a resident bf16 copy of CB0), `POST /stream` with `"model": "TontaubeV1.1-turbo"`, `"format": "pcm16"`, the default
voice (its prompt cached), one request at a time. English medium text, 269 characters, p50 over 20 warm requests.

| start_mode | adapter | first audio ms | first sound ms | x real time | chars/s |
|---|---|---|---|---|---|
| natural | bf16 | 40 | 56 | 25.2 | 400.4 |
| natural | int4 | 40 | 55 | 26.8 | 426.6 |
| fast | bf16 | 25 | 40 | 21.3 | 332.3 |
| fast | int4 | 25 | 44 | 22.2 | 345.6 |

- First audio: the first audio bytes at the client.
- First sound: the first 10 ms window of the audio with an RMS of at least -40 dBFS.
- x real time: seconds of audio divided by wall seconds of the request.

`start_mode` is the request field of the same name; the adapter is the one in `STREAM_MODEL_QUANT` (bf16 by default, the
package's int4 adapter on small GPUs). The method (client, texts, metrics) is in [scripts/speed_5090/](scripts/speed_5090/).

## TontaubeV1.1 Turbo on the CPU

`tontaube serve --model turbo --device cpu`: the native engine of `turbo/` (CB0 int4, adapter int4, no PyTorch). The
decoder is Flash's VibeVoice decoder (`flash/engine/vv_dec.h`, int8 weights, three latents per pass) at 4 threads; the
default threads are CB0 6, adapter 2, decoder 4 (`STREAM_MODEL_CPU_THREADS`). These numbers are hints for what to expect,
not requirements: no minimum CPU is stated.

Machine: AMD Ryzen 7 5800X (8 cores, 16 threads, Zen 3: AVX2, FMA, F16C, no AVX-512), 31 GB RAM, Linux, the whole CPU
reserved for the run. The server is the released code over HTTP (`POST /stream`, `"format": "pcm16"`, 24 kHz, default
voice Marcus, English, no CB0-CTC guard on the CPU, one request at a time), one warm-up request and then 5 measured
ones; the table shows the median (p50). Medium text: 269 characters (about 17 s of audio); long text: 896 characters
(about 54 s).

| start_mode | text | first audio ms | seconds per second of audio | x real time |
|---|---|---|---|---|
| natural | medium | 2178 | 0.80 | 1.25 |
| natural | long | 2246 | 0.96 | 1.04 |
| fast | medium | 1025 | 0.85 | 1.17 |
| fast | long | 816 | 0.93 | 1.07 |

- First audio: the first audio bytes at the client. With `fast` the CPU server cuts a short first piece
  (`first_segment` `short`); `natural` always takes the whole text as its first segment, so its first audio comes later.
- Seconds per second of audio: wall time of the request divided by the seconds of audio (below 1: faster than real time).
- Spread over the 5 requests: `fast` within 4 %; `natural` wider (first audio 2.1 to 3.0 s on the medium text).
- The server adds about 30 ms to the first audio of `fast` over the bare engine (measured separately), and about 200 to
  300 ms to that of `natural`; the speed per second of audio is the engine's.

### 24 kHz and 48 kHz (optional upsampler)

`STREAM_MODEL_UPSAMPLER=1` loads AP-BWE (Flash's `web/bwe.bin`); a request with `"sample_rate": 48000` then streams 48 kHz.
Same machine and method as above, `fast`, 1 warm-up and 5 measured requests, p50, one engine on the whole CPU:

| text | 24 kHz first audio ms | 24 kHz s/s | 48 kHz first audio ms | 48 kHz s/s |
|---|---|---|---|---|
| medium | 1017 | 0.853 | 1163 | 0.879 |
| long | 821 | 0.935 | 973 | 0.960 |

Alone, the upsampler needs about 28 ms per 133 ms of audio at 2 threads (about 0.4 of a core) on this CPU, 49 ms at
one thread and 14 ms at four (idle machine, no other load); next to a synthetic load of ten busy threads (a stand-in for the running chain) it was three to five times slower.

### The same model on a GPU

NVIDIA GeForce GTX 1070 Ti (8 GB, Pascal, no tensor cores), `tontaube serve --model turbo --device gpu` with the
int4 adapter, `fast`, `POST /stream`, pcm16, p50 of 5 requests after one warm-up, one request at a time:

| text | 24 kHz first audio ms | 24 kHz s/s | 48 kHz first audio ms | 48 kHz s/s |
|---|---|---|---|---|
| medium | 233 | 0.193 | 408 | 0.206 |
| long | 175 | 0.187 | 239 | 0.199 |

The upsampler runs on a high-priority CUDA stream next to the model; alone it takes about 4 ms per 133 ms of audio on this
GPU. For the RTX 5090 see the table above.
