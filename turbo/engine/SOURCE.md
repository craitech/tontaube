# The Turbo CPU engine

The files in this folder are Tontaube's own C++ engine: the CB0 model (int4), the streaming adapter and the glue that
chains them with the VibeVoice decoder of `flash/engine/`. Third-party code: the VibeVoice decoder implementation
(`flash/engine/vv_dec.h`, included by `turbo_dec.cpp`, MIT, see `THIRD_PARTY_NOTICES`) and the AP-BWE upsampler
(`flash/engine/bwe.h`, MIT). Nothing else in this folder is vendored from outside Tontaube.

Layout, by role:

- `tt_engine.cpp`, `x86_gemv.inc`, `placement.h`: the portable engine (thread pool, int4 / int8 kernels with run-time CPU
  detection, core placement).
- `vvd1.cpp`: the one-token adapter.
- `front.h`, `split.h`, `chain.h`: text front end, segmenting and the chain of CB0, adapter and decoder.
- `turbo_run.cpp`: the command line that writes latents only.

## Build

Through `flash/common/build.py` (`turbo_units()`): `python -m flash.common.build OUT_DIR --turbo` writes
`turbo_run-<system>-<machine>-<hash>` into OUT_DIR. Flags: `-std=c++17 -O3 -mf16c -mfma -pthread`, no `-march`. The SIMD
kernels carry target attributes (`TT_AVX2`, `TT_AVXVNNI`, `TT_AVX512`) and are chosen at run time by CPUID / XGETBV.
`-mf16c` is what the scalar path's fp16 conversion needs (`_cvtsh_ss`); `-mfma` lets the compiler contract `a * b + c` in
the scalar code as `-march=native` does (without it the latents are not byte-identical to the reference build); the engine
needs AVX2, FMA and F16C.

Check: `tests/native/check_no_evex.py` (no EVEX instruction outside `x86_avx512::` functions).

## Decoder and output

- `turbo_dec.h`, `turbo_dec.cpp`: the decoder. Flash's `flash/engine/tt_engine.cpp` and `vv_dec.h` (VVDec, `web/vv.bin` of
  TontaubeV1.1-Flash) are included, not copied, into an anonymous namespace; the rest of the program sees only the
  functions of `turbo_dec.h`. Needed because Flash's engine and the chain's engine define the same names (`Pool`, `File`,
  `Lin`, `Model`, ...) and must not meet at link time. Built with Flash's own flags (no `-mf16c` / `-mfma`).
- `pcm_out.h`: the lead trim, end fade, headroom gain and WAV writer, the same as the server's (`tontaube/direct/stream.py`).
- `turbo_dev.cpp`: the command line of the whole chain (text to PCM), with the decoder thread for VVDec: one latent per call.
  The end fade is applied to a tail of `fade_ms` that every piece holds back until the next one (see the file).
- `chain.h`: `VoiceCache` version 2. The decoder state after the lead latents is one float block (`dec.state`,
  `dec2.state`: `tdec_save`); the decoder fingerprint is the fingerprint of `vv.bin` mixed with the kernel family; a version 1 cache is not read (made again). The latents of `turbo_run` are unchanged.

Build: `python -m flash.common.build OUT_DIR --turbo turbo_dev` (units `turbo_dev.cpp` with the chain's flags,
`turbo_dec.cpp` with Flash's engine flags and `-I tontaube/native`).

## The library

- `turbo_native.cpp`: `libturbo_cpu`, the C API the Python engine (`turbo/cpu/engine.py`) calls through ctypes. It is `turbo_dev`'s request
  (same chain, same decoder thread, same trim / fade / headroom) with the PCM handed to a callback, voices as objects (switched when a
  request names another voice), one request at a time, cancel by a flag polled before every CB0 step / adapter frame / decoder step, and the
  AVX2 + FMA + F16C check (`cpu_features()`: CPUID and XGETBV) before any engine code runs. `turbo_dec.cpp` is the same unit as in `turbo_dev`.
  The request code duplicates `turbo_dev.cpp`'s `run_request` on purpose (neither file was restructured for it): a change of the decoder thread
  in one (e.g. a time-batched decoder call) has to be made in the other too.
- Build: `python -m flash.common.build OUT_DIR --turbo` (= `--turbo turbo_cpu`) writes `libturbo_cpu-<system>-<machine>-<hash>.so`; the
  library is cached in `$TONTAUBE_CACHE_DIR/turbo` (else `~/.cache/tontaube/turbo`), taken prebuilt from the GitHub release of this version when
  its SHA256SUMS lists it, else built with g++ on first use (`TURBO_BUILD_FROM_SOURCE=1`: never downloaded). Flags: the chain unit
  `-std=c++17 -O3 -mf16c -mfma`, Flash's engine flags for the decoder unit, both `-fvisibility=hidden` (only the `turbo_*` functions are
  exported by the project's own code), no `-march`.
