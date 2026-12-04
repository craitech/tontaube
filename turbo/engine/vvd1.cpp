// vvd1: the one-token VibeVoice adapter on the portable engine.
// (voice prompt, CB0 codes, CB0 hidden states, noise) -> CB1..CB7 picks + VibeVoice latents.
//
//   vvd1 MODEL_DIR CASE.bin [CASE2.bin ...] [--mode forced|free] [--threads N] [--cpus a,b,..] [--trace N]
//        [--reps R] [--out-dir DIR] [--no-voice-cache] [--own-noise] [--kernel scalar|neon|mm] [--act 16|8]
//        [--usdot 0|1] [--v8 0|1] [--fml 0|1] [--save-voice FILE] [--voice FILE] [--voice-f16]
//
// MODEL_DIR (export_vvd1.py): trunk.bin (16 layers + final norm + CB1 head), cb2.bin .. cb7.bin (the level rows and
// their heads), cond.bin (condition row), misc.bin (tables, input / condition maps, flow head). CASE (make_cases.py):
// inputs, noise, the reference's picks / latents / logits and traces.
// --mode forced: the reference's picks (all seven levels) and latents are fed on; free: the program's own.
//
// Per code frame s: one trunk token (position P + 1 + s), then for frame m = s - 1 the CB1 pick, the six level rows
// CB2..CB7 (position P + m), the frame condition, the condition row and, on 3 of 5 frames, the flow head (sde sampler).
// Trunk cache rows: [0, 192) ring of the trunk tokens (token s at row 191 - s % 192), [192, 192 + 2P + 1) the voice
// prefix [CB0 prompt][CB1 prompt][PAD]. Token s attends rows [192 - min(s + 1, 192), 192 + 2P + 1): one contiguous
// range = the whole prefix and the last 192 trunk tokens. Level / condition rows: ring of 192 (frame m at row m % 192),
// frame m attends rows [0, min(m + 1, 192)).
#ifndef TT_ENGINE
#define TT_ENGINE "tt_engine.cpp"  // the portable engine (runtime CPU detection), relative to this file
#endif
#define TT_NO_MAIN
#include TT_ENGINE

#include <sys/stat.h>

struct OutFile {  // TTLM writer (float32 / int32 tensors)
    struct E { std::string name; int dtype; std::vector<uint64_t> dims; std::vector<uint8_t> data; };
    std::vector<E> e;
    void put(const std::string &name, int dtype, const void *p, std::vector<uint64_t> dims) {
        size_t n = 4;
        for (uint64_t d : dims) n *= d;
        E x{name, dtype, dims, std::vector<uint8_t>(n)};
        if (n) memcpy(x.data.data(), p, n);
        e.push_back(std::move(x));
    }
    void f32(const std::string &name, const float *p, std::vector<uint64_t> dims) { put(name, 3, p, dims); }
    void i32(const std::string &name, const int32_t *p, std::vector<uint64_t> dims) { put(name, 4, p, dims); }
    bool save(const char *path) const {
        FILE *f = fopen(path, "wb");
        if (!f) return false;
        const uint32_t n = (uint32_t)e.size(), z = 0;
        fwrite("TTLM0001", 1, 8, f);
        fwrite(&n, 4, 1, f);
        fwrite(&z, 4, 1, f);
        uint64_t off = (16 + (uint64_t)n * 104 + 63) / 64 * 64;
        for (const E &x : e) {
            char name[48] = {0};
            strncpy(name, x.name.c_str(), 47);
            const uint32_t dt = x.dtype, nd = (uint32_t)x.dims.size();
            uint64_t dims[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < x.dims.size(); i++) dims[i] = x.dims[i];
            const uint64_t nb = x.data.size();
            fwrite(name, 1, 48, f); fwrite(&dt, 4, 1, f); fwrite(&nd, 4, 1, f); fwrite(dims, 8, 4, f);
            fwrite(&off, 8, 1, f); fwrite(&nb, 8, 1, f);
            off = (off + nb + 63) / 64 * 64;
        }
        for (const E &x : e) {
            const long pad = (64 - ftell(f) % 64) % 64;
            for (long i = 0; i < pad; i++) fputc(0, f);
            fwrite(x.data.data(), 1, x.data.size(), f);
        }
        fclose(f);
        return true;
    }
};

// Keys / values of cache rows [r0, r0 + n) of every layer (the voice prefix), to restore for the next request.
// v_valid: the fp16 / fp32 value rows are valid (they are not written when the int8 value cache v8 is on; the int8
// values and their scales always are).
struct Snap { int64_t r0 = 0, n = 0; bool v_valid = true; std::vector<kv_t> kv; std::vector<int8_t> v8; std::vector<float> v8s; };
static void snapshot(const Model &m, int64_t r0, int64_t n, Snap &s) {
    s.r0 = r0; s.n = n;
    s.v_valid = !m.opt.v8 || m.opt.keep_v16;
    s.kv.resize((size_t)m.NL * 2 * m.nkv * n * HD);
    s.v8.resize((size_t)m.NL * m.nkv * n * HD);
    s.v8s.resize((size_t)m.NL * m.nkv * n);
    for (int64_t l = 0; l < m.NL; l++)
        for (int64_t i = 0; i < m.nkv; i++) {
            for (int kvs = 0; kvs < 2; kvs++)
                memcpy(s.kv.data() + (((l * 2 + kvs) * m.nkv + i) * n) * HD,
                       m.kv + (((l * 2 + kvs) * m.nkv + i) * m.S + r0) * HD, (size_t)n * HD * sizeof(kv_t));
            const int8_t *vh = m.v8 + (size_t)(l * m.nkv + i) * m.S * HD;
            for (int64_t j = 0; j < n; j++) {
                for (int d = 0; d < HD; d++) s.v8[((l * m.nkv + i) * n + j) * HD + d] = vh[v8_index(m.S, d, r0 + j)];
                s.v8s[(l * m.nkv + i) * n + j] = m.v8s[(l * m.nkv + i) * m.S + r0 + j];
            }
        }
}
// A snapshot without valid value rows (taken with v8 on) restored into a model without v8: the values are the int8
// ones times their scale (what the v8 run attended to).
static void restore(Model &m, const Snap &s) {
    const int64_t n = s.n, r0 = s.r0;
    const bool deq = !s.v_valid && !m.opt.v8;
    for (int64_t l = 0; l < m.NL; l++)
        for (int64_t i = 0; i < m.nkv; i++) {
            for (int kvs = 0; kvs < 2; kvs++) {
                if (kvs == 1 && deq) continue;
                memcpy(m.kv + (((l * 2 + kvs) * m.nkv + i) * m.S + r0) * HD,
                       s.kv.data() + (((l * 2 + kvs) * m.nkv + i) * n) * HD, (size_t)n * HD * sizeof(kv_t));
            }
            int8_t *vh = m.v8 + (size_t)(l * m.nkv + i) * m.S * HD;
            for (int64_t j = 0; j < n; j++) {
                for (int d = 0; d < HD; d++) vh[v8_index(m.S, d, r0 + j)] = s.v8[((l * m.nkv + i) * n + j) * HD + d];
                m.v8s[(l * m.nkv + i) * m.S + r0 + j] = s.v8s[(l * m.nkv + i) * n + j];
                if (deq) {
                    kv_t *vd = m.kv + (((l * 2 + 1) * m.nkv + i) * m.S + r0 + j) * HD;
                    const float sc = s.v8s[(l * m.nkv + i) * n + j];
                    for (int d = 0; d < HD; d++) vd[d] = (kv_t)((float)s.v8[((l * m.nkv + i) * n + j) * HD + d] * sc);
                }
            }
        }
}

// ---- per-voice file (--save-voice / --voice): the prefix rows of the trunk cache, portable between CPUs.
// "VVDVOICE" + int64 [version 1, P, Np, NL, nkv, HD, dtype (0 float32, 1 float16), v_valid, prompt key, model
// fingerprint], then per layer l and kv head i (in that order) the key rows [Np][HD], the value rows [Np][HD] (only
// when v_valid) in dtype, then per layer / head the int8 values [Np][HD] (untransposed) and their scales float32 [Np].
// Keys are stored rotated (RoPE applied), as the cache holds them. The reader converts to its own cache type.
static inline uint16_t f2h(float v) {
#ifdef __aarch64__
    const __fp16 h = (__fp16)v;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
#else
    return _cvtss_sh(v, 0);
#endif
}
struct VoiceFile {
    int64_t P = 0, hd = HD, dtype = 0;
    uint64_t key = 0, fp = 0;
    Snap snap;
    static const int NH = 10;
    static bool write(const char *path, const Snap &s, int64_t P, int64_t NL, int64_t nkv, uint64_t key, uint64_t fp, bool f16) {
        FILE *f = fopen(path, "wb");
        if (!f) return false;
        const int64_t h[NH] = {1, P, s.n, NL, nkv, HD, f16 ? 1 : 0, s.v_valid ? 1 : 0, (int64_t)key, (int64_t)fp};
        fwrite("VVDVOICE", 1, 8, f);
        fwrite(h, 8, NH, f);
        std::vector<uint16_t> t16;
        auto rows = [&](const kv_t *p) {
            const size_t n = (size_t)s.n * HD;
            if (!f16) {
                std::vector<float> t(n);
                for (size_t k = 0; k < n; k++) t[k] = (float)p[k];
                fwrite(t.data(), 4, n, f);
            } else {
                t16.resize(n);
                for (size_t k = 0; k < n; k++) t16[k] = f2h((float)p[k]);
                fwrite(t16.data(), 2, n, f);
            }
        };
        for (int64_t l = 0; l < NL; l++)
            for (int64_t i = 0; i < nkv; i++) {
                rows(s.kv.data() + (((l * 2) * nkv + i) * s.n) * HD);
                if (s.v_valid) rows(s.kv.data() + (((l * 2 + 1) * nkv + i) * s.n) * HD);
            }
        fwrite(s.v8.data(), 1, s.v8.size(), f);
        fwrite(s.v8s.data(), 4, s.v8s.size(), f);
        return fclose(f) == 0;
    }
    // false: unreadable / wrong shape (message on stderr)
    bool read(const char *path, const Model &m) {
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "cannot read voice file %s\n", path); return false; }
        char mg[8];
        int64_t h[NH];
        if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "VVDVOICE", 8) || fread(h, 8, NH, f) != NH || h[0] != 1) {
            fprintf(stderr, "%s is not a vvd1 voice file (version 1)\n", path);
            fclose(f);
            return false;
        }
        P = h[1];
        const int64_t Np = h[2];
        if (h[3] != m.NL || h[4] != m.nkv || h[5] != HD || Np != 2 * P + 1 || P < 1 || Np + 192 > m.S) {
            fprintf(stderr, "voice file %s does not fit the model (layers %lld/%lld, kv heads %lld/%lld, P %lld)\n", path,
                    (long long)h[3], (long long)m.NL, (long long)h[4], (long long)m.nkv, (long long)P);
            fclose(f);
            return false;
        }
        dtype = h[6];
        key = (uint64_t)h[8];
        fp = (uint64_t)h[9];
        Snap &s = snap;
        s.r0 = 192; s.n = Np; s.v_valid = h[7] != 0;
        s.kv.assign((size_t)m.NL * 2 * m.nkv * Np * HD, (kv_t)0);
        s.v8.resize((size_t)m.NL * m.nkv * Np * HD);
        s.v8s.resize((size_t)m.NL * m.nkv * Np);
        bool ok = true;
        std::vector<float> t32;
        std::vector<uint16_t> t16;
        auto rows = [&](kv_t *p) {
            const size_t n = (size_t)Np * HD;
            if (dtype == 0) {
                t32.resize(n);
                ok = ok && fread(t32.data(), 4, n, f) == n;
                for (size_t k = 0; k < n; k++) p[k] = (kv_t)t32[k];
            } else {
                t16.resize(n);
                ok = ok && fread(t16.data(), 2, n, f) == n;
                for (size_t k = 0; k < n; k++) p[k] = (kv_t)h2f(t16[k]);
            }
        };
        for (int64_t l = 0; l < m.NL; l++)
            for (int64_t i = 0; i < m.nkv; i++) {
                rows(s.kv.data() + (((l * 2) * m.nkv + i) * Np) * HD);
                if (s.v_valid) rows(s.kv.data() + (((l * 2 + 1) * m.nkv + i) * Np) * HD);
            }
        ok = ok && fread(s.v8.data(), 1, s.v8.size(), f) == s.v8.size();
        ok = ok && fread(s.v8s.data(), 4, s.v8s.size(), f) == s.v8s.size();
        fclose(f);
        if (!ok) fprintf(stderr, "voice file %s is truncated\n", path);
        return ok;
    }
};

static inline float silu1(float v) { return v / (1.f + std::exp(-v)); }
// y = W x (+ b) for small K (the 8-d code vectors), sequential sums
static void dense(const float *w, int64_t N, int64_t K, const float *x, float *y, const float *bias, bool add) {
    for (int64_t n = 0; n < N; n++) {
        float acc = bias ? bias[n] : 0.f;
        for (int64_t k = 0; k < K; k++) acc += w[n * K + k] * x[k];
        y[n] = add ? y[n] + acc : acc;
    }
}
static void layernorm_plain(const float *x, int64_t n, float *out) {  // no affine, eps 1e-6, biased variance
    double mean = 0, var = 0;
    for (int64_t i = 0; i < n; i++) mean += x[i];
    mean /= (double)n;
    for (int64_t i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
    const float r = 1.f / std::sqrt((float)(var / (double)n) + 1e-6f), mu = (float)mean;
    for (int64_t i = 0; i < n; i++) out[i] = (x[i] - mu) * r;
}
static inline void vadd(float *y, const float *a, int64_t n) { for (int64_t i = 0; i < n; i++) y[i] += a[i]; }
static void top2(const float *z, int64_t n, int &b, float &margin) {
    b = 0;
    for (int64_t i = 1; i < n; i++)
        if (z[i] > z[b]) b = (int)i;  // first maximum, as torch.argmax
    float s = -INFINITY;
    for (int64_t i = 0; i < n; i++)
        if (i != b) s = std::max(s, z[i]);
    margin = z[b] - s;
}

// Code frame whose trunk state produces latent t (model.py readout_pos) and the latent read at code frame s, or -1.
static inline int64_t readout_pos(int64_t t) { return (5 * (t + 1) + 2) / 3; }
static int64_t readout_latent(int64_t s) {
    const int64_t t = (3 * s) / 5 - 1;
    for (int64_t c : {t, t + 1})
        if (c >= 0 && readout_pos(c) == s) return c;
    return -1;
}

// model.py frame_noise: standard normal start noise of (seed, absolute latent frame), a counter hash + Box-Muller.
static inline uint64_t pcg(uint64_t x) {
    const uint64_t M = 0xFFFFFFFFull;
    x = (x * 747796405ull + 2891336453ull) & M;
    const uint64_t w = (((x >> ((x >> 28) + 4)) ^ x) * 277803737ull) & M;
    return ((w >> 22) ^ w) & M;
}
static inline uint64_t noise_base(int64_t seed, int64_t t_abs) {  // per (seed, absolute latent frame)
    const uint64_t M = 0xFFFFFFFFull, sd = (uint64_t)seed, t = (uint64_t)t_abs;
    return pcg(pcg(pcg(sd & M) ^ ((sd >> 32) & M)) ^ pcg(t & M));
}
// standard normals of a counter key: Box-Muller on two hashed uniforms per dimension (double math, cast to float)
static void hash_normals(uint64_t key, float *out, int dim) {
    for (int d = 0; d < dim; d++) {
        const double u1 = ((double)pcg(key ^ pcg(2 * (uint64_t)d + 1)) + 0.5) / 4294967296.0;
        const double u2 = ((double)pcg(key ^ pcg(2 * (uint64_t)d + 2 + 1000003)) + 0.5) / 4294967296.0;
        out[d] = (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(2 * M_PI * u2));
    }
}
static void frame_noise(int64_t seed, int64_t t_abs, float *out, int dim = 64) {
    hash_normals(noise_base(seed, t_abs), out, dim);
}
// Fresh noise after Euler step `step` (0 .. steps - 2) of latent t_abs: the same hash, one more counter level, so it is
// a pure function of (seed, latent index, step, dimension) and identical on every device (README, section "Noise").
static void step_noise(int64_t seed, int64_t t_abs, int step, float *out, int dim = 64) {
    hash_normals(pcg(noise_base(seed, t_abs) ^ pcg(0x10000000ull + (uint64_t)step)), out, dim);
}

static const int NLV = 6;  // level rows CB2..CB7

struct Level {
    Model m;
    File f;
    Lin r_cur, r_prev, head_g, head_s;
    const float *g_norm = nullptr, *table = nullptr;  // condition-map norm; this level's 1024-d code vectors
    bool running_sum = false;                         // CB6 / CB7: r_cur reads the running code sum
    std::vector<float> g, sum, sum_prev;              // output; code sum through this level (this / previous frame)
    double t = 0;
};

struct Adapter {
    static const int64_t WN = 192, D = 1024, C = 2048, FW = 768, LD = 64, NC = 4096, PMAX = 125;
    Model trunk, crow;
    File ft, fc, fm;
    Level lv[NLV];
    const float *centroids, *cb1_vecs, *etab, *pad_emb, *absent, *phase, *cb0_proj, *cb1_proj, *head_c1, *readout_norm,
        *cr_in_norm, *frame_emb, *tm, *lat_mean;
    float noise_scale = 0.8f, keep = 0.f, fresh = 0.6f, churn = 1.f, lat_scale = 1.f;
    int steps = 24, nb = 4;
    // The flow head's step count (--flow-steps N; the app's FLOW_STEPS): 0 or the export's own count (24) keeps the
    // exported time table `flow.tm`; another N takes `flow.tm.N` from <dir>/flow_tm.bin (export_flow_tm.py), the same
    // t_mlp(timestep_embedding(i / N)) the reference computes. Nothing else changes: solver, churn, noise scale,
    // renoise, the uniform grid t_i = i / N.
    int flow_steps = 0, exported_steps = 24;
    File ftm;
    Lin side_proj, fb_proj, cond_in, hp[2], cr_in, cr_out, f_in, f_cond, f_fada, f_out, f_ada[8], f_fc1[8], f_fc2[8];
    int64_t W = 0;
    std::vector<float> xin, b0, b1, b2, ws, adab, fadab, h, xn, gn, rn, hc1, ext, pv, fm_, crx, cond_, fb, s3h0, s3h1;
    std::vector<float> term[NLV];
    bool has_fb = false;
    int prev_c1 = -1;
    int64_t P = 0, Np = 0;
    // voice-prefix cache: hash of the prompt -> keys / values of the prefix rows
    bool voice_cache = true, prefix_cached = false;
    std::map<uint64_t, Snap> voices;
    const Snap *psnap = nullptr;  // the voice prefix rows of the current voice (restart() restores them): voice file, cache or own
    Snap own_snap;
    std::string voice_in, voice_out;  // --voice / --save-voice
    bool voice_f16 = false, prefix_from_file = false;
    VoiceFile vfile;                  // loaded once from voice_in
    // timing (seconds)
    double t_prefix = 0, t_emb = 0, t_trunk = 0, t_cb1 = 0, t_cond = 0, t_crow = 0, t_flow = 0;
    OutFile *tr = nullptr;  // traces of the current frame (or null)

    const float *E(int level, int code) const { return etab + ((int64_t)(level - 1) * NC + code) * D; }  // CB1..CB7
    void lin(const Lin &L, const float *x, float *y, int M = 1) { trunk.linear(L, x, y, M); }

    void load(const std::string &dir, Pool *pool, const Options &opt) {
        auto open = [&](File &f, const char *n) {
            const std::string p = dir + "/" + n;
            if (!f.open(p.c_str())) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(2); }
        };
        open(ft, "trunk.bin"); open(fc, "cond.bin"); open(fm, "misc.bin");
        for (int i = 0; i < NLV; i++) open(lv[i].f, ("cb" + std::to_string(i + 2) + ".bin").c_str());
        trunk.pool = crow.pool = pool;
        trunk.opt = crow.opt = opt;
        trunk.load(ft, WN + 2 * PMAX + 1);
        crow.load(fc, WN);
        for (Level &l : lv) { l.m.pool = pool; l.m.opt = opt; l.m.load(l.f, WN); }
        if (opt.neon) { trunk.pack_all(); crow.pack_all(); for (Level &l : lv) l.m.pack_all(); }
        auto F = [&](const std::string &n) { return (const float *)fm.get(n).p; };
        const int32_t *c = (const int32_t *)fm.get("cfg_misc").p;
        steps = c[1]; nb = c[3];
        if (c[2] != WN || c[4] != PMAX || c[5] != NLV || c[6] != 2 || nb > 8) { fprintf(stderr, "unexpected cfg_misc\n"); exit(2); }
        const float *cf = F("cfg_misc_f");
        noise_scale = cf[0]; keep = cf[1]; fresh = cf[2]; lat_scale = cf[3]; churn = cf[4];
        centroids = F("centroids"); cb1_vecs = F("cb1_vecs"); etab = F("e_tables"); pad_emb = F("pad_emb");
        absent = F("absent"); phase = F("phase_emb"); cb0_proj = F("cb0_proj"); cb1_proj = F("cb1_proj");
        head_c1 = F("head_c1"); readout_norm = F("readout_norm"); cr_in_norm = F("cond_row.in_norm");
        frame_emb = F("cond_row.frame_emb"); tm = F("flow.tm"); lat_mean = F("lat_mean");
        exported_steps = steps;
        if (flow_steps > 0 && flow_steps != steps) {
            const std::string p = dir + "/flow_tm.bin", key = "flow.tm." + std::to_string(flow_steps);
            if (!ftm.open(p.c_str()) || !ftm.has(key)) {
                fprintf(stderr, "--flow-steps %d: %s has no time table %s (export_flow_tm.py --out %s --steps %d)\n", flow_steps,
                        p.c_str(), key.c_str(), dir.c_str(), flow_steps);
                exit(2);
            }
            const Tensor &t = ftm.get(key);
            if (t.dtype != 3 || t.ndim != 2 || t.dims[0] != (uint64_t)flow_steps || t.dims[1] != (uint64_t)FW) {
                fprintf(stderr, "%s: %s is not [%d, %lld] float32\n", p.c_str(), key.c_str(), flow_steps, (long long)FW);
                exit(2);
            }
            tm = (const float *)t.p;
            steps = flow_steps;
        }
        auto L = [&](Lin &l, const std::string &n) {
            l.load(fm, n);
            if (opt.neon) pack_lin(l, opt);
        };
        L(side_proj, "side_proj"); L(fb_proj, "fb_proj"); L(cond_in, "cond_in");
        L(hp[0], "head_prev.0"); L(hp[1], "head_prev.1");
        L(cr_in, "cond_row.in_proj"); L(cr_out, "cond_row.out_proj");
        L(f_in, "flow.in_proj"); L(f_cond, "flow.cond_proj"); L(f_fada, "flow.final_ada"); L(f_out, "flow.out");
        for (int i = 0; i < nb; i++) {
            const std::string p = "flow.blocks." + std::to_string(i) + ".";
            L(f_ada[i], p + "ada"); L(f_fc1[i], p + "fc1"); L(f_fc2[i], p + "fc2");
        }
        for (int i = 0; i < NLV; i++) {
            Level &l = lv[i];
            const std::string p = "cb" + std::to_string(i + 2) + ".";
            L(l.r_cur, p + "r_cur"); L(l.r_prev, p + "r_prev"); L(l.head_g, p + "head_g"); L(l.head_s, p + "head_s");
            l.g_norm = F(p + "g_norm");
            l.table = etab + (int64_t)(i + 1) * NC * D;  // CB(i + 2)
            l.running_sum = i >= 4;
            l.g.assign(D, 0.f); l.sum.assign(D, 0.f); l.sum_prev.assign(D, 0.f);
        }
        W = trunk.W;
        xin.assign(D, 0.f);
        for (auto *v : {&b0, &b1, &b2, &ws}) v->assign(MB * W, 0.f);
        adab.resize((size_t)nb * steps * 3 * FW);
        fadab.resize((size_t)steps * 2 * FW);
        for (auto *v : {&h, &xn, &gn, &crx}) v->assign(D, 0.f);
        for (auto *v : {&rn, &hc1, &ext, &pv, &fm_, &cond_}) v->assign(C, 0.f);
        for (auto &t : term) t.assign(C, 0.f);
        s3h0.assign(D, 0.f); s3h1.assign(D, 0.f);
        fb.assign(LD, 0.f);
    }
    // all of the adapter's models on this pool (placement: the pool is chosen after loading)
    void set_pool(Pool *p) {
        trunk.pool = crow.pool = p;
        for (Level &l : lv) l.m.pool = p;
    }
    // placement.h: the linears of one frame, as a frame runs them (the trunk's layers subsampled and scaled; the
    // condition-row output and the flow head x 3/5: the frames that read a latent; the flow head's per-step layers 24
    // times in a row, its adaptive-norm maps in 3 passes). All through the trunk model's linear(), as lin() does.
    void bench_items(std::vector<BenchItem> &out) {
        bench_items_model(trunk, out, 4);  // trunk layers + the CB1 head
        for (auto &L : crow.layers) for (const Lin *x : {&L.qkv, &L.o, &L.gate_up, &L.down}) out.push_back({&trunk, {x}, 1, 1.0});
        for (Level &l : lv) {
            bench_items_model(l.m, out, 64);
            for (const Lin *x : {&l.r_cur, &l.r_prev, &l.head_g, &l.head_s}) out.push_back({&trunk, {x}, 1, 1.0});
        }
        for (const Lin *x : {&side_proj, &cond_in, &hp[0], &hp[1], &cr_in}) out.push_back({&trunk, {x}, 1, 1.0});
        const double lat = 0.6;
        for (const Lin *x : {&fb_proj, &cr_out, &f_cond}) out.push_back({&trunk, {x}, 1, lat});
        BenchItem ada{&trunk, {}, (steps + MB - 1) / MB, lat}, step{&trunk, {&f_in}, steps, lat};
        for (int i = 0; i < nb; i++) { ada.seq.push_back(&f_ada[i]); step.seq.push_back(&f_fc1[i]); step.seq.push_back(&f_fc2[i]); }
        ada.seq.push_back(&f_fada);
        step.seq.push_back(&f_out);
        out.push_back(ada);
        out.push_back(step);
    }
    // bytes of the linear layers as stored (dense fp32, or codes + fp16 scales / mins per group)
    static size_t lin_bytes(const Lin &l) {
        return l.kind == 2 ? (size_t)l.N * l.K * 4 : (size_t)l.N * l.G * ((l.kind == 0 ? 32 : 128) + 4);
    }
    size_t weight_bytes() const {
        size_t b = 0;
        auto stack = [&](const Model &m) {
            for (auto &l : m.layers) b += lin_bytes(l.qkv) + lin_bytes(l.o) + lin_bytes(l.gate_up) + lin_bytes(l.down);
            b += lin_bytes(m.fc1) + lin_bytes(m.fc2);
        };
        stack(trunk); stack(crow);
        for (const Level &l : lv) {
            stack(l.m);
            for (const Lin *x : {&l.r_cur, &l.r_prev, &l.head_g, &l.head_s}) b += lin_bytes(*x);
        }
        for (const Lin *x : {&side_proj, &fb_proj, &cond_in, &hp[0], &hp[1], &cr_in, &cr_out, &f_in, &f_cond, &f_fada, &f_out})
            b += lin_bytes(*x);
        for (int i = 0; i < nb; i++) b += lin_bytes(f_ada[i]) + lin_bytes(f_fc1[i]) + lin_bytes(f_fc2[i]);
        return b;
    }

    // identity of the weights the prefix depends on (trunk.bin, misc.bin): FNV-1a over the sizes and 256 sampled blocks
    // A recording made with another flow-head step count is another recording: lead latents (the cache) must not be
    // reused across counts. 0 at the export's own count, so the caches made before stay valid.
    uint64_t steps_salt() const { return steps == exported_steps ? 0 : 0x9E3779B97F4A7C15ull * (uint64_t)steps; }
    uint64_t model_fingerprint() const {
        uint64_t h = 1469598103934665603ull;
        for (const File *f : {&ft, &fm}) {
            auto mix = [&](const void *p, size_t n) {
                for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t *)p)[i]; h *= 1099511628211ull; }
            };
            mix(&f->size, 8);
            const size_t blk = 4096;
            for (size_t k = 0; k < 256 && f->size > blk * 256; k++) mix(f->base + (f->size - blk) / 255 * k, blk);
        }
        return h;
    }

    // The voice prefix [CB0 prompt P][CB1 prompt P][PAD] (model.py build_prefix), causal, at trunk rows 192.. . A voice
    // seen before (same codes and latents) is restored from the cache instead of recomputed.
    void start(const int32_t *pcodes, int64_t P_, const float *plat, int64_t Pl, OutFile *trace) {
        const double t0 = now_s();
        P = P_;
        Np = 2 * P + 1;
        if (P < 1 || P > PMAX) { fprintf(stderr, "voice prompt of %lld code frames (1..%lld)\n", (long long)P, (long long)PMAX); exit(2); }
        uint64_t key = 1469598103934665603ull;  // FNV-1a over the prompt
        auto mix = [&](const void *p, size_t n) {
            for (size_t i = 0; i < n; i++) { key ^= ((const uint8_t *)p)[i]; key *= 1099511628211ull; }
        };
        mix(&P, 8); mix(&Pl, 8); mix(pcodes, (size_t)P * 2 * 4); mix(plat, (size_t)Pl * LD * 4);
        prefix_cached = prefix_from_file = false;
        auto it = voices.find(key);
        if (!voice_in.empty()) {  // a shipped voice: no prefix pass; its P replaces the case's
            if (vfile.snap.n == 0) {
                if (!vfile.read(voice_in.c_str(), trunk)) exit(2);
                if (vfile.fp != model_fingerprint()) {
                    fprintf(stderr, "voice file %s was made with other weights (trunk.bin / misc.bin fingerprint differs)\n", voice_in.c_str());
                    exit(2);
                }
            }
            P = vfile.P;
            Np = 2 * P + 1;
            restore(trunk, vfile.snap);
            psnap = &vfile.snap;
            prefix_cached = prefix_from_file = true;
            if (vfile.key != key)
                fprintf(stderr, "[voice] note: the case's prompt differs from the one in %s (case P %lld, file P %lld): using the file\n",
                        voice_in.c_str(), (long long)P_, (long long)P);
        } else if (voice_cache && it != voices.end() && !trace) {
            restore(trunk, it->second);
            psnap = &it->second;
            prefix_cached = true;
        } else {
            std::vector<float> emb((size_t)Np * D), pos(Np), pout;
            for (int64_t u = 0; u < P; u++) {
                dense(cb0_proj, D, 8, centroids + (int64_t)pcodes[2 * u] * 8, emb.data() + u * D, nullptr, false);
                dense(cb1_proj, D, 8, cb1_vecs + (int64_t)pcodes[2 * u + 1] * 8, emb.data() + (P + u) * D, nullptr, false);
                pos[u] = pos[P + u] = (float)(u + 1);
            }
            for (int64_t k = 0; k < Pl; k++) {  // prompt latent k goes into CB0 prompt token readout_pos(k) + 1
                const int64_t u = readout_pos(k) + 1;
                if (u < P) {
                    lin(fb_proj, plat + k * LD, b0.data());
                    vadd(emb.data() + u * D, b0.data(), D);
                }
            }
            memcpy(emb.data() + (Np - 1) * D, pad_emb, D * sizeof(float));
            pos[Np - 1] = (float)P;
            if (trace) pout.resize((size_t)Np * D);
            for (int64_t i = 0; i < Np; i += MB) {
                const int M = (int)std::min<int64_t>(MB, Np - i);
                int64_t wrow[MB], a0[MB], a1[MB];
                for (int m = 0; m < M; m++) { wrow[m] = WN + i + m; a0[m] = WN; a1[m] = WN + i + m + 1; }
                if (trace) trunk.layer_hook = [&, i](int64_t l, const float *x, int M2) {
                    if (l == trunk.NL - 1) memcpy(pout.data() + i * D, x, (size_t)M2 * D * sizeof(float));
                };
                trunk.step(emb.data() + i * D, pos.data() + i, 0, M, wrow, a0, a1);
            }
            trunk.layer_hook = nullptr;
            if (trace) {
                trace->f32("tr.prefix.emb", emb.data(), {(uint64_t)Np, (uint64_t)D});
                trace->f32("tr.prefix.out", pout.data(), {(uint64_t)Np, (uint64_t)D});
            }
            if (voice_cache) { snapshot(trunk, WN, Np, voices[key]); psnap = &voices[key]; }
            else if (!trace) { snapshot(trunk, WN, Np, own_snap); psnap = &own_snap; }  // a restart needs the rows again
            else psnap = nullptr;
        }
        if (!voice_out.empty()) {
            Snap sv;
            snapshot(trunk, WN, Np, sv);
            if (!VoiceFile::write(voice_out.c_str(), sv, P, trunk.NL, trunk.nkv, key, model_fingerprint(), voice_f16 || sizeof(kv_t) == 2)) {
                fprintf(stderr, "cannot write %s\n", voice_out.c_str());
                exit(2);
            }
            fprintf(stderr, "[voice] wrote %s (P %lld, %s%s)\n", voice_out.c_str(), (long long)P,
                    voice_f16 || sizeof(kv_t) == 2 ? "float16" : "float32", sv.v_valid ? "" : ", no fp value rows (v8 on)");
            voice_out.clear();
        }
        reset_stream();
        t_prefix += now_s() - t0;
    }

    // The per-stream state a new adapter stream starts from: code sums, the sums of the two frames before, the fed-back
    // latent and the CB1 input (frame counter and positions are the caller's: frame() takes the stream's own s).
    void reset_stream() {
        for (Level &l : lv) l.sum_prev.assign(D, 0.f);
        s3h0.assign(D, 0.f); s3h1.assign(D, 0.f);
        has_fb = false;
        prev_c1 = -1;
    }
    // A new adapter stream on the same voice (segment restart, tontaube/direct/engine.py DirectStream._restart):
    // the cached voice-prefix rows come back into the trunk cache (~7 ms) and the per-stream state is zero again; P and
    // Np stay. The ring rows of the trunk, the level rows and the condition rows need no clearing: their visible ranges
    // (nA = min(s + 1, 192), row_step's e = min(m + 1, 192)) start empty at s = 0 / m = 0. Returns false when no prefix
    // snapshot exists (start() ran with a trace).
    bool restart() {
        if (!psnap) return false;
        const double t0 = now_s();
        restore(trunk, *psnap);
        reset_stream();
        t_prefix += now_s() - t0;
        return true;
    }

    // One row step of a Model (level or condition row) for frame m; x [D] -> hidden state in m.hid.
    void row_step(Model &md, const float *x, int64_t m, const char *trace_name, int64_t s) {
        const float qpos = (float)(P + m);
        const int64_t r = m % WN, z0 = 0, e = std::min<int64_t>(m + 1, WN);
        std::vector<float> tb;
        if (tr) {
            tb.assign(x, x + D);
            md.layer_hook = [&](int64_t, const float *y, int) { tb.insert(tb.end(), y, y + D); };
        }
        md.step(x, &qpos, 0, 1, &r, &z0, &e);
        md.layer_hook = nullptr;
        if (tr) {
            char nm[64];
            snprintf(nm, sizeof nm, "tr.s%03lld.%s", (long long)s, trace_name);
            tr->f32(nm, tb.data(), {(uint64_t)md.NL + 1, (uint64_t)D});
        }
    }

    // Code frame s. cb0 / present / side [2048]: the CB0 code, whether the frame exists, the CB0 model's state.
    // force [7]: the codes of frame s - 1 to feed on instead of the own picks (or null); flat [64]: the latent to feed
    // back instead of the own sample (or null); nstart [64] / nfresh [steps - 1][64]: the noise of the latent read
    // here (if any). Outputs: picks [7], logits [7][4096] (frames s >= 1), lat [64] / cond [2048] (when a latent is
    // read). given: flat is this frame's latent (a recorded one, the start mode's lead cache): neither the frame's
    // condition output nor the flow head runs, lat = flat (cond untouched). Returns the latent index read at this frame, or -1.
    int64_t frame(int64_t s, int cb0, bool present, const float *side, const int32_t *force, const float *flat,
                  const float *nstart, const float *nfresh, int32_t *picks, float *margins, float *logits, float *lat,
                  float *cond, bool given = false) {
        char nm[64];
        double t0 = now_s();
        float *x = xin.data();
        if (present) {
            dense(cb0_proj, D, 8, centroids + (int64_t)cb0 * 8, x, nullptr, false);
            lin(side_proj, side, b0.data());
            vadd(x, b0.data(), D);
        } else {
            memcpy(x, absent, D * sizeof(float));
        }
        if (has_fb) {
            lin(fb_proj, fb.data(), b0.data());
            vadd(x, b0.data(), D);
        }
        has_fb = false;
        if (s == 1) {
            vadd(x, pad_emb, D);
        } else if (s >= 2) {
            dense(cb1_proj, D, 8, cb1_vecs + (int64_t)prev_c1 * 8, b0.data(), nullptr, false);
            vadd(x, b0.data(), D);
        }
        t_emb += now_s() - t0;
        t0 = now_s();
        const int64_t nA = std::min<int64_t>(s + 1, WN), wrow = WN - 1 - (s % WN), a0 = WN - nA, a1 = WN + Np;
        const float pos = (float)(P + 1 + s);
        std::vector<float> tb;
        if (tr) {
            tb.assign(x, x + D);
            trunk.layer_hook = [&](int64_t, const float *y, int) { tb.insert(tb.end(), y, y + D); };
        }
        trunk.step(x, &pos, 0, 1, &wrow, &a0, &a1);
        trunk.layer_hook = nullptr;
        if (tr) {
            snprintf(nm, sizeof nm, "tr.s%03lld.trunk", (long long)s);
            tr->f32(nm, tb.data(), {(uint64_t)trunk.NL + 1, (uint64_t)D});
        }
        memcpy(h.data(), trunk.hid, D * sizeof(float));
        t_trunk += now_s() - t0;
        const int64_t m = s - 1;
        if (m < 0) return -1;

        // CB1 from the trunk state
        t0 = now_s();
        int own;
        trunk.head(logits, h.data());
        top2(logits, NC, own, margins[0]);
        picks[0] = own;
        const int c1 = force ? force[0] : own;
        t_cb1 += now_s() - t0;

        // level rows CB2..CB7: input = norm(previous output) + r_cur(code vector or running sum) + r_prev(previous
        // frame's code sum through this level)
        rmsnorm(h.data(), trunk.norm, D, trunk.eps, xn.data());  // final_norm(h)
        const float *e_prev = E(1, c1), *sum_in = nullptr;
        std::vector<float> run(E(1, c1), E(1, c1) + D);          // running sum E1 + .. + Ek of this frame
        for (int i = 0; i < NLV; i++) {
            Level &l = lv[i];
            t0 = now_s();
            const float *cur = l.running_sum ? run.data() : e_prev;
            lin(l.r_cur, cur, b0.data());
            lin(l.r_prev, l.sum_prev.data(), b1.data());
            float *u = b2.data();
            for (int64_t k = 0; k < D; k++) u[k] = (xn[k] + b0[k]) + b1[k];
            row_step(l.m, u, m, (std::string("cb") + std::to_string(i + 2)).c_str(), s);
            memcpy(l.g.data(), l.m.hid, D * sizeof(float));
            float *lg = logits + (int64_t)(i + 1) * NC;
            l.m.head(lg, l.g.data());
            top2(lg, NC, own, margins[i + 1]);
            picks[i + 1] = own;
            const int ck = force ? force[i + 1] : own;
            const float *ek = l.table + (int64_t)ck * D;
            if (i == 0) for (int64_t k = 0; k < D; k++) l.sum[k] = E(1, c1)[k] + ek[k];   // vec(c1, c2)
            else for (int64_t k = 0; k < D; k++) l.sum[k] = sum_in[k] + ek[k];
            sum_in = l.sum.data();
            memcpy(run.data(), l.sum.data(), D * sizeof(float));
            e_prev = ek;
            rmsnorm(l.g.data(), l.m.norm, D, l.m.eps, xn.data());  // input of the next level
            // this level's condition term: head_g(g_norm(g)) + head_s(code sum through this level)
            rmsnorm(l.g.data(), l.g_norm, D, l.m.eps, gn.data());
            lin(l.head_g, gn.data(), b0.data());
            lin(l.head_s, l.sum.data(), b1.data());
            for (int64_t k = 0; k < C; k++) term[i][k] = b0[k] + b1[k];
            l.t += now_s() - t0;
        }
        // frame condition
        t0 = now_s();
        const Level &l3 = lv[1];
        for (int64_t k = 0; k < C; k++) ext[k] = ((term[2][k] + term[3][k]) + term[4][k]) + term[5][k];
        lin(hp[0], s3h0.data(), b0.data());    // code sum through CB3 of frame m - 1
        lin(hp[1], s3h1.data(), b1.data());    // ... of frame m - 2
        for (int64_t k = 0; k < C; k++) pv[k] = b0[k] + b1[k];
        lin(cond_in, h.data(), b0.data());     // the raw trunk state
        rmsnorm(b0.data(), readout_norm, C, trunk.eps, rn.data());
        dense(head_c1, C, 8, cb1_vecs + (int64_t)c1 * 8, hc1.data(), nullptr, false);
        for (int64_t k = 0; k < C; k++) fm_[k] = (((rn[k] + hc1[k]) + term[0][k]) + term[1][k]) + (pv[k] + ext[k]);
        if (tr) { snprintf(nm, sizeof nm, "tr.s%03lld.fm", (long long)s); tr->f32(nm, fm_.data(), {(uint64_t)C}); }
        t_cond += now_s() - t0;

        // condition row: in_proj(in_norm(fm)) + frame_emb[m % 5], two layers
        t0 = now_s();
        rmsnorm(fm_.data(), cr_in_norm, C, crow.eps, b1.data());
        lin(cr_in, b1.data(), b0.data());
        const float *fe = frame_emb + (m % 5) * D;
        for (int64_t k = 0; k < D; k++) crx[k] = b0[k] + fe[k];
        row_step(crow, crx.data(), m, "cr", s);
        t_crow += now_s() - t0;

        const int64_t t = readout_latent(s);
        if (t >= 0 && given && flat) {
            memcpy(lat, flat, LD * sizeof(float));
            memcpy(fb.data(), flat, LD * sizeof(float));
            has_fb = true;  // goes into the next trunk token
        } else if (t >= 0) {
            t0 = now_s();
            rmsnorm(crow.hid, crow.norm, D, crow.eps, b1.data());
            lin(cr_out, b1.data(), b2.data());
            if (tr) { snprintf(nm, sizeof nm, "tr.s%03lld.crout", (long long)s); tr->f32(nm, b2.data(), {(uint64_t)C}); }
            const float *pe = phase + (t % 3) * C;
            for (int64_t k = 0; k < C; k++)
                cond[k] = ((((((rn[k] + pe[k]) + hc1[k]) + term[0][k]) + term[1][k]) + pv[k]) + ext[k]) + b2[k];
            if (tr) { snprintf(nm, sizeof nm, "tr.s%03lld.cond", (long long)s); tr->f32(nm, cond, {(uint64_t)C}); }
            t_crow += now_s() - t0;
            t0 = now_s();
            flow(cond, nstart, nfresh, lat);
            t_flow += now_s() - t0;
            memcpy(fb.data(), flat ? flat : lat, LD * sizeof(float));
            has_fb = true;  // goes into the next trunk token
        }
        memcpy(s3h1.data(), s3h0.data(), D * sizeof(float));
        memcpy(s3h0.data(), l3.sum.data(), D * sizeof(float));
        for (Level &l : lv) l.sum_prev = l.sum;
        prev_c1 = c1;
        return t;
    }

    // FlowHead.sample, solver "sde": x = noise_scale * noise; per step the predicted clean latent and noise, the noise
    // replaced by fresh noise x renoise (churn 1), x at the next time; no fresh noise after the last step.
    void flow(const float *cond, const float *nstart, const float *nfresh, float *x) {
        float c0[FW], hb[FW], y[FW], v[LD], gate[FW];
        lin(f_cond, cond, b0.data());
        memcpy(c0, b0.data(), sizeof c0);
        // the adaptive-norm parameters depend on the condition and the step only: all steps in batched passes
        for (int i0 = 0; i0 < steps; i0 += MB) {
            const int M = std::min<int>(MB, steps - i0);
            for (int r = 0; r < M; r++)
                for (int64_t k = 0; k < FW; k++) ws[r * W + k] = silu1(c0[k] + tm[(i0 + r) * FW + k]);
            for (int b = 0; b < nb; b++) {
                lin(f_ada[b], ws.data(), b1.data(), M);
                for (int r = 0; r < M; r++)
                    memcpy(adab.data() + ((size_t)b * steps + i0 + r) * 3 * FW, b1.data() + r * W, 3 * FW * sizeof(float));
            }
            lin(f_fada, ws.data(), b1.data(), M);
            for (int r = 0; r < M; r++)
                memcpy(fadab.data() + (size_t)(i0 + r) * 2 * FW, b1.data() + r * W, 2 * FW * sizeof(float));
        }
        for (int64_t k = 0; k < LD; k++) x[k] = nstart[k] * noise_scale;
        for (int i = 0; i < steps; i++) {
            lin(f_in, x, b0.data());
            memcpy(hb, b0.data(), sizeof hb);
            for (int b = 0; b < nb; b++) {
                const float *a = adab.data() + ((size_t)b * steps + i) * 3 * FW;  // shift, scale, gate
                layernorm_plain(hb, FW, y);
                for (int64_t k = 0; k < FW; k++) y[k] = y[k] * (1.f + a[FW + k]) + a[k];
                memcpy(gate, a + 2 * FW, sizeof gate);
                lin(f_fc1[b], y, b0.data());
                for (int64_t k = 0; k < f_fc1[b].N; k++) b0[k] = silu1(b0[k]);
                lin(f_fc2[b], b0.data(), b1.data());
                for (int64_t k = 0; k < FW; k++) hb[k] = hb[k] + gate[k] * b1[k];
            }
            const float *a = fadab.data() + (size_t)i * 2 * FW;
            layernorm_plain(hb, FW, y);
            for (int64_t k = 0; k < FW; k++) y[k] = y[k] * (1.f + a[FW + k]) + a[k];
            lin(f_out, y, b0.data());
            memcpy(v, b0.data(), sizeof v);
            // the python floats of model.py, cast to float32 as torch does for a tensor-scalar op
            const double t = (double)i / steps, t1 = (double)(i + 1) / steps;
            const float omt = (float)(1.0 - t), ft = (float)t, ft1 = (float)t1, omt1 = (float)(1.0 - t1);
            for (int64_t k = 0; k < LD; k++) {
                const float x1 = x[k] + omt * v[k];
                float ep = x[k] - ft * v[k];
                if (i < steps - 1 && churn > 0.f) ep = keep * ep + fresh * nfresh[(int64_t)i * LD + k];
                x[k] = ft1 * x1 + omt1 * ep;
            }
        }
    }
};

struct Case {
    File f;
    std::string path;
    int64_t J = 0, T = 0, P = 0, Pl = 0, ntr = 0, steps = 0, t_abs0 = 0, K = 0, seed = 0;
    std::vector<int64_t> starts;  // global code frames r_k at which new adapter streams start (segment restarts), increasing
    const int32_t *cb0 = nullptr, *present = nullptr, *pcodes = nullptr, *ref_picks = nullptr;
    const float *side = nullptr, *plat = nullptr, *nstart = nullptr, *nfresh = nullptr, *ref_lat = nullptr,
                *ref_logits = nullptr, *ref_margin = nullptr;
    bool open(const std::string &p) {
        path = p;
        if (!f.open(p.c_str())) return false;
        const int32_t *d = (const int32_t *)f.get("dims").p;
        J = d[0]; T = d[1]; P = d[2]; Pl = d[3]; ntr = d[4]; steps = d[5]; t_abs0 = d[6]; K = d[7];
        const uint32_t *sd = (const uint32_t *)f.get("seed").p;
        seed = (int64_t)(((uint64_t)sd[1] << 32) | sd[0]);
        cb0 = (const int32_t *)f.get("cb0").p;
        present = (const int32_t *)f.get("present").p;
        side = (const float *)f.get("side").p;
        pcodes = (const int32_t *)f.get("prompt_codes").p;
        plat = (const float *)f.get("prompt_lat").p;
        auto opt = [&](const char *n) { return f.has(n) ? (const void *)f.get(n).p : nullptr; };
        nstart = (const float *)opt("noise_start");
        nfresh = (const float *)opt("noise_fresh");
        ref_picks = (const int32_t *)opt("ref.picks");
        ref_lat = (const float *)opt("ref.lat");
        ref_logits = (const float *)opt("ref.logits");
        ref_margin = (const float *)opt("ref.margin");
        if (f.has("starts")) {
            const Tensor &t = f.get("starts");
            for (uint64_t i = 0; i < t.nbytes / 4; i++) starts.push_back(((const int32_t *)t.p)[i]);
        }
        return true;
    }
};

static double rel_rms(const float *a, const float *b, int64_t n, double *max_abs = nullptr) {
    double num = 0, den = 0, mx = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = (double)a[i] - b[i];
        num += d * d;
        den += (double)b[i] * b[i];
        mx = std::max(mx, std::fabs(d));
    }
    if (max_abs) *max_abs = mx;
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL_DIR CASE.bin [CASE2.bin ...] [--mode forced|free] [--threads N] [--cpus a,b] "
                        "[--trace N] [--reps R] [--out-dir DIR] [--no-voice-cache] [--own-noise] [--flow-steps N] [--kernel K] [--act B]\n", argv[0]);
        return 1;
    }
    Options opt;
    cpu_defaults(opt);  // every path this CPU has (the engine detects i8mm / fp16fml at run time)
    int threads = 1, reps = 1, flow_steps = 0;
    std::vector<int> cpus;
    std::vector<std::string> cases;
    std::string out_dir;
    bool forced = true, voice_cache = true, own_noise = false, voice_f16 = false;
    std::string voice_in, voice_out;
    int64_t trace_frames = -1;  // -1: as many as the case has traces of
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--threads") threads = atoi(val().c_str());
        else if (a == "--cpus") {
            const std::string v = val();
            size_t p = 0;
            while (p < v.size()) { cpus.push_back(atoi(v.c_str() + p)); p = v.find(',', p); if (p == std::string::npos) break; p++; }
        } else if (a == "--mode") {
            const std::string v = val();
            if (v != "forced" && v != "free") { fprintf(stderr, "--mode forced|free\n"); return 1; }
            forced = v == "forced";
        } else if (a == "--trace") trace_frames = atoll(val().c_str());
        else if (a == "--reps") reps = atoi(val().c_str());
        else if (a == "--out-dir") out_dir = val();
        else if (a == "--no-voice-cache") voice_cache = false;
        else if (a == "--own-noise") own_noise = true;
        else if (a == "--flow-steps") flow_steps = atoi(val().c_str());
        else if (a == "--voice") voice_in = val();
        else if (a == "--save-voice") voice_out = val();
        else if (a == "--voice-f16") voice_f16 = true;
        else if (a == "--usdot") opt.usdot = atoi(val().c_str()) != 0;
        else if (a == "--v8") opt.v8 = atoi(val().c_str()) != 0;
        else if (a == "--fml") opt.fml = atoi(val().c_str()) != 0;
        else if (a == "--act") opt.act_bits = atoi(val().c_str());
        else if (a == "--kernel") { const std::string k = val(); if (!kernel_option(opt, k)) { fprintf(stderr, "unknown --kernel %s (scalar neon mm avx2 avxvnni avx512)\n", k.c_str()); return 1; } }
        else if (a == "--chunk") opt.chunk = atoll(val().c_str());
        else if (a[0] != '-') cases.push_back(a);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (!voice_in.empty() && !voice_out.empty()) { fprintf(stderr, "--voice and --save-voice together make no sense\n"); return 1; }
    if (!voice_out.empty() && cases.size() != 1) { fprintf(stderr, "--save-voice needs exactly one case (one voice)\n"); return 1; }
    cpu_resolve(opt);  // refuses (and switches off) what this CPU lacks; prints the choice
    const double tl = now_s();
    Pool pool;
    pool.start(threads, cpus);
    Adapter ad;
    ad.voice_cache = voice_cache;
    ad.voice_in = voice_in; ad.voice_out = voice_out; ad.voice_f16 = voice_f16;
    ad.flow_steps = flow_steps;
    ad.load(argv[1], &pool, opt);
    fprintf(stderr, "[load] %.1f s, adapter weights %zu MiB, threads %d, %s kernels, act int%d, flow head %d steps\n", now_s() - tl,
            ad.weight_bytes() >> 20, threads, kernel_name(opt).c_str(), opt.act_bits, ad.steps);
    const int64_t NC = Adapter::NC, LD = Adapter::LD, C = Adapter::C;
    int bad = 0;
    for (size_t ci = 0; ci < cases.size(); ci++) {
        Case cs;
        if (!cs.open(cases[ci])) { fprintf(stderr, "cannot read %s\n", cases[ci].c_str()); return 2; }
        const int64_t J = cs.J, T = cs.T, Jm = J - 1, ntr = trace_frames < 0 ? cs.ntr : trace_frames;
        if (cs.steps != ad.steps) { fprintf(stderr, "case noise for %lld steps, model %d\n", (long long)cs.steps, ad.steps); return 2; }
        if (forced && !cs.ref_picks) { fprintf(stderr, "--mode forced needs the reference picks / latents\n"); return 2; }
        // noise: the case's (exactly as the reference drew it) or, --own-noise / none in the case, the device's own:
        // start noise frame_noise (a port of model.py's) and fresh noise step_noise, both counter hashes of
        // (seed, absolute latent index, [step], dimension): reproducible on every device (README, "Noise")
        std::vector<float> ns((size_t)T * LD), nf((size_t)T * (ad.steps - 1) * LD);
        for (int64_t t = 0; t < T; t++) frame_noise(cs.seed, cs.t_abs0 + t, ns.data() + t * LD);
        if (cs.nstart) {
            double mx = 0;
            rel_rms(ns.data(), cs.nstart, T * LD, &mx);
            printf("NOISE %s frame_noise port vs the case's start noise: max abs diff %.3g\n", cs.path.c_str(), mx);
        }
        if (own_noise || !cs.nstart || !cs.nfresh) {
            for (int64_t t = 0; t < T; t++)
                for (int i = 0; i < ad.steps - 1; i++)
                    step_noise(cs.seed, cs.t_abs0 + t, i, nf.data() + ((size_t)t * (ad.steps - 1) + i) * LD);
            uint64_t hs = 1469598103934665603ull, hf = hs;  // FNV-1a over the bytes: equal on equal noise, across devices
            for (size_t i = 0; i < ns.size() * 4; i++) { hs ^= ((const uint8_t *)ns.data())[i]; hs *= 1099511628211ull; }
            for (size_t i = 0; i < nf.size() * 4; i++) { hf ^= ((const uint8_t *)nf.data())[i]; hf *= 1099511628211ull; }
            double m1 = 0, m2 = 0;
            for (float v : nf) { m1 += v; m2 += (double)v * v; }
            m1 /= (double)nf.size(); m2 = std::sqrt(m2 / (double)nf.size() - m1 * m1);
            printf("NOISE %s own noise (counter hash, seed %lld, t_abs0 %lld): start fnv %016llx, fresh fnv %016llx, fresh mean %.4f std %.4f (%zu values)\n",
                   cs.path.c_str(), (long long)cs.seed, (long long)cs.t_abs0, (unsigned long long)hs, (unsigned long long)hf, m1, m2, nf.size());
        } else {
            memcpy(ns.data(), cs.nstart, ns.size() * sizeof(float));
            memcpy(nf.data(), cs.nfresh, nf.size() * sizeof(float));
        }
        std::vector<int32_t> picks((size_t)7 * Jm, -1);
        std::vector<float> margins((size_t)7 * Jm, 0.f), lat((size_t)T * LD, 0.f), cond((size_t)T * C, 0.f),
            logits((size_t)7 * NC), lgsave;
        for (int rep = 0; rep < reps; rep++) {
            OutFile of;
            ad.t_prefix = ad.t_emb = ad.t_trunk = ad.t_cb1 = ad.t_cond = ad.t_crow = ad.t_flow = 0;
            for (Level &l : ad.lv) l.t = 0;
            const bool trace = rep == 0 && ntr > 0 && !out_dir.empty();
            if (rep == 0) lgsave.assign((size_t)Jm * 7 * NC, 0.f);
            const double tr0 = now_s();
            ad.start(cs.pcodes, cs.P, cs.plat, cs.Pl, trace ? &of : nullptr);
            double t_first = -1;
            // adapter streams (segment restarts): stream k starts at the global code frame rs[k - 1] with
            // frame r run again as its frame 0 (the old stream's last frame was r); its local frame counter is s = g - r,
            // its latents sit at 3 r / 5 + t (noise, reference latents, outputs are indexed by that global index)
            int64_t r_cur = 0;
            size_t ri = 0;
            auto do_frame = [&](int64_t g) {
                const int64_t s = g - r_cur, m = s - 1, t = m >= 0 ? readout_latent(s) : -1;
                const int64_t tg = t >= 0 ? 3 * r_cur / 5 + t : -1, mg = g - 1;  // global latent index, global CB1-row frame
                ad.tr = trace && r_cur == 0 && s < ntr ? &of : nullptr;
                int32_t force[7], pk[7];
                float mgn[7], lt[64], ct[2048];
                if (forced && m >= 0)
                    for (int k = 0; k < 7; k++) force[k] = cs.ref_picks[(int64_t)k * Jm + mg];
                const bool fl = forced && tg >= 0 && tg < T;
                const int64_t tt = ad.frame(s, cs.cb0[g], cs.present[g] != 0, cs.side + g * 2048, forced && m >= 0 ? force : nullptr,
                                            fl ? cs.ref_lat + tg * LD : nullptr, tg >= 0 ? ns.data() + tg * LD : nullptr,
                                            tg >= 0 ? nf.data() + tg * (ad.steps - 1) * LD : nullptr, pk, mgn,
                                            logits.data(), lt, ct);
                if (m >= 0) {
                    for (int k = 0; k < 7; k++) { picks[(size_t)k * Jm + mg] = pk[k]; margins[(size_t)k * Jm + mg] = mgn[k]; }
                    if (rep == 0) memcpy(lgsave.data() + (size_t)mg * 7 * NC, logits.data(), 7 * NC * sizeof(float));
                }
                if (tt >= 0 && 3 * r_cur / 5 + tt < T) {
                    const int64_t tgo = 3 * r_cur / 5 + tt;
                    memcpy(lat.data() + tgo * LD, lt, sizeof lt);
                    memcpy(cond.data() + tgo * C, ct, sizeof ct);
                    if (t_first < 0) t_first = now_s() - tr0;
                }
            };
            for (int64_t g = 0; g < J; g++) {
                do_frame(g);
                if (ri < cs.starts.size() && cs.starts[ri] == g && g < cs.K) {  // frame g ended an adapter stream: the next starts
                    if (!ad.restart()) { fprintf(stderr, "restart needs the voice prefix snapshot (not with --trace on a cache-less run)\n"); return 2; }
                    r_cur = g;
                    ri++;
                    do_frame(g);
                }
            }
            ad.tr = nullptr;
            const double wall = now_s() - tr0, audio_s = T * 3200.0 / 24000.0;
            double t_lv[NLV], t_levels = 0;
            for (int i = 0; i < NLV; i++) { t_lv[i] = ad.lv[i].t; t_levels += t_lv[i]; }
            const double steady = ad.t_emb + ad.t_trunk + ad.t_cb1 + t_levels + ad.t_cond + ad.t_crow + ad.t_flow;
            printf("RUN case=%s mode=%s rep=%d audio_s=%.3f wall_s=%.3f rtf=%.3f first_latent_s=%.3f | prefix %.3f%s | "
                   "inputs %.3f trunk %.3f cb1 %.3f levels %.3f (cb2 %.3f cb3 %.3f cb4 %.3f cb5 %.3f cb6 %.3f cb7 %.3f) "
                   "cond %.3f cond_row %.3f flow %.3f | steady_rtf=%.3f\n",
                   cs.path.c_str(), forced ? "forced" : "free", rep, audio_s, wall, wall / audio_s, t_first, ad.t_prefix,
                   ad.prefix_from_file ? " (voice file)" : ad.prefix_cached ? " (voice cache)" : "", ad.t_emb, ad.t_trunk, ad.t_cb1, t_levels, t_lv[0], t_lv[1],
                   t_lv[2], t_lv[3], t_lv[4], t_lv[5], ad.t_cond, ad.t_crow, ad.t_flow, steady / audio_s);
            fflush(stdout);
            if (rep == 0 && !out_dir.empty()) {
                of.i32("picks", picks.data(), {7, (uint64_t)Jm});
                of.f32("margin", margins.data(), {7, (uint64_t)Jm});
                of.f32("lat", lat.data(), {(uint64_t)T, (uint64_t)LD});
                std::vector<float> raw((size_t)T * LD);
                for (int64_t t = 0; t < T; t++)
                    for (int64_t k = 0; k < LD; k++) raw[t * LD + k] = lat[t * LD + k] * ad.lat_scale + ad.lat_mean[k];
                of.f32("lat_raw", raw.data(), {(uint64_t)T, (uint64_t)LD});
                of.f32("cond", cond.data(), {(uint64_t)T, (uint64_t)C});
                of.f32("logits", lgsave.data(), {(uint64_t)Jm, 7, (uint64_t)NC});
                std::string stem = cs.path.substr(cs.path.find_last_of('/') + 1);
                stem = stem.substr(0, stem.rfind('.'));
                mkdir(out_dir.c_str(), 0755);
                const std::string op = out_dir + "/" + stem + "_" + (forced ? "forced" : "free") + ".bin";
                if (!of.save(op.c_str())) { fprintf(stderr, "cannot write %s\n", op.c_str()); return 2; }
            }
        }
        // the gate: picks and latents against the reference
        if (cs.ref_picks && cs.ref_lat) {
            int64_t flips[7] = {0}, n_shown = 0, first_flip = -1;
            for (int64_t m = 0; m < Jm; m++)
                for (int k = 0; k < 7; k++) {
                    const int32_t r = cs.ref_picks[(int64_t)k * Jm + m], o = picks[(size_t)k * Jm + m];
                    if (r == o) continue;
                    flips[k]++;
                    if (first_flip < 0) first_flip = m;
                    if (n_shown++ < 12) {
                        // margins: the reference's logit of its pick minus its logit of ours, and the same in ours
                        const float *rl = cs.ref_logits ? cs.ref_logits + ((size_t)m * 7 + k) * NC : nullptr;
                        const float *ol = lgsave.data() + ((size_t)m * 7 + k) * NC;
                        printf("FLIP case=%s mode=%s frame m=%lld (code frame s=%lld) CB%d: ref %d ours %d | ref margin %.3g, "
                               "our margin %.3g, ref top-2 gap %.3g\n", cs.path.c_str(), forced ? "forced" : "free",
                               (long long)m, (long long)(m + 1), k + 1, r, o, rl ? rl[r] - rl[o] : NAN, ol[o] - ol[r],
                               cs.ref_margin ? cs.ref_margin[(int64_t)k * Jm + m] : NAN);
                    }
                }
            double mx = 0, lg_max = 0, lg_rel = 0;
            const double rr = rel_rms(lat.data(), cs.ref_lat, T * LD, &mx);
            if (cs.ref_logits) {
                lg_rel = rel_rms(lgsave.data(), cs.ref_logits, Jm * 7 * NC, &lg_max);
            }
            int64_t n_flip = 0;
            for (int k = 0; k < 7; k++) n_flip += flips[k];
            // free mode: the latent error up to the first flip (after a flip the runs diverge)
            char pre[96] = "";
            if (!forced && first_flip >= 0) {
                int64_t tf = 0;
                while (tf < T && readout_pos(tf) - 1 < first_flip) tf++;
                snprintf(pre, sizeof pre, " (latents before the first flip, t < %lld: %.3e)", (long long)tf,
                         tf > 0 ? rel_rms(lat.data(), cs.ref_lat, tf * LD) : 0.0);
            }
            const double tol = forced ? 1e-4 : 1e-3;
            const bool pass = n_flip == 0 && rr <= tol;
            bad += !pass;
            printf("GATE case=%s mode=%s picks %lld/%lld equal (flips CB1..CB7: %lld %lld %lld %lld %lld %lld %lld) | latents "
                   "rel_rms %.3e max_abs %.3e%s | logits rel_rms %.3e max_abs %.3e | %s (tol %.0e)\n",
                   cs.path.c_str(), forced ? "forced" : "free", (long long)(7 * Jm - n_flip), (long long)(7 * Jm),
                   (long long)flips[0], (long long)flips[1], (long long)flips[2], (long long)flips[3], (long long)flips[4],
                   (long long)flips[5], (long long)flips[6], rr, mx, pre, lg_rel, lg_max, pass ? "PASS" : "FAIL", tol);
            fflush(stdout);
        }
    }
    return bad ? 3 : 0;
}
