// The decoder of Turbo's CPU chain, as a small interface between two translation units.
//
// The chain (chain.h) and the decoder (Flash's VVDec) both come with their own tt_engine.cpp. The two
// are diverged descendants that define the same names (Pool, File, Lin, Model, ...), so they cannot share a translation
// unit, and must not meet at link time either: turbo_dec.cpp includes Flash's engine inside an anonymous namespace and
// shows the rest of the program only the functions below (plain types, no engine type).
//
// One decoder = one VibeVoice acoustic decoder (web/vv.bin of TontaubeAI/TontaubeV1.1-Flash) on its own thread pool.
// It decodes one latent (64 values, the raw VibeVoice scale) into 3,200 samples (133 ms at 24 kHz) per call with the
// exact causal state of every convolution, so the audio does not depend on how latents are grouped into calls
// (tdec_step_n decodes several latents per weight pass, bit-identical to one at a time). One
// caller at a time per decoder.
#pragma once
#include <cstddef>
#include <string>
#include <cstdint>
#include <vector>

struct TurboDec;
enum { TDEC_LATENT = 64, TDEC_HOP = 3200 };

// Loads vv.bin; `threads` workers (the calling thread is the first), thread i pinned to cpus[i] when cpus is not empty.
// Returns null and sets *err (a message) when the file is missing, not a decoder, or the CPU lacks AVX2 + FMA + F16C.
TurboDec *tdec_create(const char *vv_bin, int threads, const std::vector<int> &cpus, std::string *err);
void tdec_destroy(TurboDec *d);
void tdec_reset(TurboDec *d);                                 // the zero state: the start of a stream
size_t tdec_state_size(const TurboDec *d);                    // floats
void tdec_save(const TurboDec *d, float *dst);                // the whole streaming state, tdec_state_size() floats
void tdec_load(TurboDec *d, const float *src);                // exactly as if nothing had been decoded since the save
void tdec_step(TurboDec *d, const float *lat, float *audio);  // one latent [64] -> 3,200 samples; advances the state
// n consecutive latents [n][64] -> n * 3,200 samples in one pass (time batching: the weights are read once for the n latents,
// about 1/n of the memory traffic per latent). The audio and the new state are bit-identical to n tdec_step calls in turn,
// for any n >= 1 (a partial group at the end of a stream, or a group cut at the lead boundary, is fine). Larger n makes the
// next call with a bigger n allocate; call it once with the largest n you will use before timing anything.
void tdec_step_n(TurboDec *d, int n, const float *lat, float *audio);
// Seconds spent so far per decoder stage (7 stages, then the head) and the number of latents decoded: for timing and profiling.
// out: 9 doubles (unused entries 0); returns the stage count + 1.
int tdec_stage_seconds(const TurboDec *d, double *out9, int64_t *latents);
// Identity of the decoder's numbers: the weight file (size and 256 sampled blocks, FNV-1a) mixed with the kernel family
// the CPU runs (AVX2 / AVX-VNNI / AVX-512), so a saved state of other weights or other kernels is not taken for its own.
uint64_t tdec_fingerprint(const TurboDec *d);
const char *tdec_kernel_name(const TurboDec *d);              // "avx2" | "avxvnni" | "avx512"

// The upsampler of Flash's release (flash/engine/bwe.h, AP-BWE, weights web/bwe.bin): 24 kHz -> 48 kHz, streaming (pieces of any size;
// about 52 ms look-ahead, so a piece comes out slightly behind; finish flushes the rest and resets). It runs on the decoder's pool,
// on the caller's thread, one stream at a time; the decoder and the upsampler are never called at once.
bool tdec_bwe_load(TurboDec *d, const char *bwe_bin, std::string *err);
bool tdec_bwe_loaded(const TurboDec *d);
void tdec_bwe_reset(TurboDec *d);                                                   // a new stream
void tdec_bwe_push(TurboDec *d, const float *x, int64_t n, std::vector<float> &out48);   // n samples at 24 kHz -> appends the finished 48 kHz ones
void tdec_bwe_finish(TurboDec *d, std::vector<float> &out48);                      // the end of the stream: appends the rest (2 x all samples in, in all)
