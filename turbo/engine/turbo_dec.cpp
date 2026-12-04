// Turbo's decoder: Flash's VibeVoice decoder (flash/engine/vv_dec.h) behind the interface of turbo_dec.h.
// See turbo_dec.h for why this is a unit of its own. Flash's engine goes into an anonymous namespace so that its names
// (Pool, File, Lin, Model, kern::, plat::, ...) are private to this file and cannot meet the chain engine's.
// Everything the engine's files include from the system is included here first, outside the namespace.
#include "turbo_dec.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <cpuid.h>
#include <dirent.h>
#include <fcntl.h>
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
#include "../../flash/engine/tt_engine.cpp"
#include "../../flash/engine/vv_dec.h"
#include "../../flash/engine/bwe.h"
}  // namespace

struct TurboDec {
    Pool pool;
    VVDec vv;
    Model bm;           // the upsampler's view of the engine: its pool and the kernel options (no language model is loaded)
    BWE bwe;
    bool has_bwe = false;
    uint64_t fp = 0;
    const char *kernel = "avx2";
};

static uint64_t fnv_file(const char *path, uint64_t h) {   // size and 256 sampled blocks of 4096 bytes, as chain.h file_fingerprint
    FILE *f = fopen(path, "rb");
    if (!f) return h;
    auto mix = [&](const void *p, size_t n) { for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t *)p)[i]; h *= 1099511628211ull; } };
    fseek(f, 0, SEEK_END);
    const uint64_t size = (uint64_t)ftell(f);
    mix(&size, 8);
    const size_t blk = 4096;
    std::vector<uint8_t> b(blk);
    for (size_t k = 0; k < 256 && size > blk * 256; k++) {
        fseek(f, (long)((size - blk) / 255 * k), SEEK_SET);
        const size_t r = fread(b.data(), 1, blk, f);
        mix(b.data(), r);
    }
    fclose(f);
    return h;
}

TurboDec *tdec_create(const char *vv_bin, int threads, const std::vector<int> &cpus, std::string *err) {
    if (!kern::has_avx2()) {
        if (err) *err = "this CPU lacks AVX2, FMA or F16C, which the decoder needs";
        return nullptr;
    }
    std::unique_ptr<TurboDec> d(new TurboDec());
    d->pool.start(std::max(1, threads), cpus);
    if (!d->vv.load(vv_bin, &d->pool)) {
        if (err) *err = std::string("cannot read the decoder weights ") + vv_bin;
        return nullptr;
    }
    if (d->vv.HOP != TDEC_HOP || d->vv.LAT != TDEC_LATENT || !d->vv.x86) {
        if (err) *err = std::string(vv_bin) + " is not a VibeVoice decoder of 64-value latents and 3,200 samples per latent (or has no x86 path)";
        return nullptr;
    }
    d->kernel = kern::has_avx512() ? "avx512" : kern::has_avxvnni() ? "avxvnni" : "avx2";
    const uint64_t kid = (uint64_t)kern::has_avx512() | (uint64_t)kern::has_avxvnni() << 1 | (uint64_t)kern::has_vnni256() << 2;
    d->fp = fnv_file(vv_bin, 1469598103934665603ull) ^ (kid * 0x9E3779B97F4A7C15ull);
    return d.release();
}
void tdec_destroy(TurboDec *d) { delete d; }
void tdec_reset(TurboDec *d) { d->vv.reset(); }
size_t tdec_state_size(const TurboDec *d) { return d->vv.state_size(); }
void tdec_save(const TurboDec *d, float *dst) { d->vv.save_state(dst); }
void tdec_load(TurboDec *d, const float *src) { d->vv.load_state(src); }
void tdec_step(TurboDec *d, const float *lat, float *audio) { d->vv.decode(lat, audio); }
void tdec_step_n(TurboDec *d, int n, const float *lat, float *audio) { d->vv.decode_n(n, lat, audio); }
int tdec_stage_seconds(const TurboDec *d, double *out9, int64_t *latents) {
    for (int i = 0; i < 9; i++) out9[i] = d->vv.t_stage[i];
    if (latents) *latents = d->vv.calls;
    return d->vv.NS + 1;
}
uint64_t tdec_fingerprint(const TurboDec *d) { return d->fp; }
const char *tdec_kernel_name(const TurboDec *d) { return d->kernel; }

// ---- the upsampler (AP-BWE, bwe.bin of the Flash release; one stream at a time, on the decoder's pool)
bool tdec_bwe_load(TurboDec *d, const char *bwe_bin, std::string *err) {
    d->bm.pool = &d->pool;
    native_kernels(d->bm.opt);
    if (!d->bwe.load(bwe_bin, &d->bm)) {
        if (err) *err = std::string("cannot read the upsampler weights ") + bwe_bin;
        return false;
    }
    d->has_bwe = true;
    return true;
}
bool tdec_bwe_loaded(const TurboDec *d) { return d->has_bwe; }
void tdec_bwe_reset(TurboDec *d) { if (d->has_bwe) d->bwe.reset(); }
void tdec_bwe_push(TurboDec *d, const float *x, int64_t n, std::vector<float> &out48) { d->bwe.push(x, n, out48); }
void tdec_bwe_finish(TurboDec *d, std::vector<float> &out48) { d->bwe.finish(out48); }
