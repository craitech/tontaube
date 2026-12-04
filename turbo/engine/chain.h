// The engine of one utterance: text -> CB0 codes (TontaubeV1.1 CB0 model, int4) -> one-token adapter -> VibeVoice
// latents, streamed one latent at a time, on loaded models. turbo_run (turbo_run.cpp) and the library (turbo_native.cpp)
// both run it, so the command line and the library compute the same thing.
//
// What runs (as tontaube/direct/stream.py, tontaube/inference.py _generate_semantic_segment,
// tontaube/direct/tap.py, tontaube/direct/engine.py; the text is split into segments by split.h, one CB0 call per segment, the adapter
// restarts at each segment boundary: run() below; the description here is segment 0):
//   prompt  [voice CB0 codes][<|im_start|>LANGUAGE : TAG<|im_end|>\n + text + \n][PAD][codes], positions
//           tontaube/model/positions.prefill_positions (voice 1..P, text from P + 1, PAD at P, the codes from P + 1,
//           shifted so the last prompt token sits at its sequence index) + chunk_realign_offset 25 for RoPE.
//           codes: start mode natural: the forced silence code 3716; fast: the lead codes 3716 12794 12794 12794 12374
//           (tontaube/config.py STREAM_MODEL_LEAD_CODES), whose states come out of the prefill.
//   prefill passes of 8 tokens, the prompt's codes in one last pass (natural: the silence code alone).
//   decode  one token per step; sampling as tontaube/lite/sampling.sample (Cb0Sampler); min_tokens and the token
//           limit count the prompt's codes (fast: 5, natural: 1).
//   adapter code j and its state go to adapter frame j; after the last code the frames up to the last whole latent
//           run as absent.
//
// The speed-ups (README "The fast path"), none of which changes what CB0 samples per seed:
//   1. Voice block from the cache. The voice tokens come first and attention is causal, so their keys / values are the
//      same for every text of the voice, except that the prompt's position shift moves them: voice token i sits at
//      position i + 1 + (number of text tokens) + 25. The cache keeps the keys before RoPE (after k_norm) and the
//      values, computed with the block alone at positions 1..Pv; a request rotates the keys to its own positions and
//      writes the rows as the prefill would. Not bit-identical to computing the block inside the request (its later
//      layers see the block's own attention at other absolute positions: other rounding), see README.
//   2. CB0 and the adapter on their own threads and pools: the CB0 thread prefills, samples and steps; code j and its
//      state go through a queue to the adapter thread, which runs frame j while CB0 computes code j + 1. Bit-identical
//      to the sequential order (each part's arithmetic is independent of its thread count and of the other part).
//   4. Start mode fast with the lead cache: the three latents inside the lead codes come from the voice cache
//      (recorded from the first fast request of the voice: Adapter::frame(given)), so their frames run the trunk and
//      level rows (their CB0 states depend on the text) but no flow head; the caller does not decode them (the decoder
//      state after them is in the cache too, turbo_native.cpp).
#pragma once
#include "front.h"

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

static const int32_t LEAD_CODES[] = {3716, 12794, 12794, 12794, 12374};  // tontaube/config.py STREAM_MODEL_LEAD_CODES
static const int N_LEAD_CODES = 5, N_LEAD_LATENTS = 3;                   // START_MODE_LEAD_LATENTS["fast"]
// start mode fastest: STREAM_MODEL_LEAD_CODES_SHORT, START_MODE_LEAD_LATENTS["fastest"] = 1, and the header carries the slider
// tokens FASTEST_START_CONTROLS (pause 3): FrontEnd::headers_fastest
static const int32_t LEAD_CODES_SHORT[] = {3716, 12733};
static const int N_LEAD_CODES_SHORT = 2, N_LEAD_LATENTS_SHORT = 1;
struct LeadSpec { const int32_t *codes; int nc, nl; };   // the lead codes of a start mode and the latents inside them
static inline LeadSpec lead_spec(bool fastest) {
    return fastest ? LeadSpec{LEAD_CODES_SHORT, N_LEAD_CODES_SHORT, N_LEAD_LATENTS_SHORT} : LeadSpec{LEAD_CODES, N_LEAD_CODES, N_LEAD_LATENTS};
}

// identity of a weight file (size and 256 sampled blocks, FNV-1a), as Adapter::model_fingerprint
static uint64_t file_fingerprint(const File &f, uint64_t h = 1469598103934665603ull) {
    auto mix = [&](const void *p, size_t n) {
        for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t *)p)[i]; h *= 1099511628211ull; }
    };
    mix(&f.size, 8);
    const size_t blk = 4096;
    for (size_t k = 0; k < 256 && f.size > blk * 256; k++) mix(f.base + (f.size - blk) / 255 * k, blk);
    return h;
}
// the kernels the cached numbers were computed with (a cache made by other kernels is recomputed)
static int64_t kernel_id(const Options &o) {
#ifdef __aarch64__
    const int64_t arch = 1;
#else
    const int64_t arch = 0;
#endif
    return arch | (int64_t)o.neon << 1 | (int64_t)o.mm << 2 | (int64_t)o.usdot << 3 | (int64_t)o.v8 << 4 |
           (int64_t)o.fml << 5 | (int64_t)o.act_bits << 8 | (int64_t)o.kv_sim8 << 16 | (int64_t)o.coarse << 20;
}

// ---------------------------------------------------------------- the per-voice cache file (TTLM)
//   cb0kv.k, cb0kv.v  float32 [NL][nkv][Pv][HD]: the CB0 voice block, keys after k_norm before RoPE, values
//   cb0kv.ids         int32 [Pv]: the block's token ids (the key)
//   lead.lat          float32 [3][64]: the start mode fast's lead latents (adapter scale), lead.seed int32 [2]
//   dec.state         float32 [n]: the decoder's streaming state after the lead latents (one block, turbo_dec.h tdec_save)
//   meta              int32 [12]: version, Pv, NL, nkv, HD, kernel id, fingerprints (CB0, adapter, decoder; 2 each)
//   Version 2 (Turbo): the decoder state is one float block of Flash's VVDec; version 1 is
//   not read, the cache is made again.
struct VoiceCache {
    int64_t Pv = 0, kern = 0;
    std::vector<int32_t> ids;
    std::vector<float> k, v;
    uint64_t fp_cb0 = 0, fp_ad = 0, fp_dec = 0;
    std::vector<float> lead;     // [3][64] or empty
    int64_t lead_seed = 0;
    std::vector<float> dec;  // empty: no decoder state
    // start mode fastest: its own lead latent (1) and decoder state after it (keys lead2.* / dec2.* / meta2 in the file)
    std::vector<float> lead2;
    int64_t lead2_seed = 0;
    uint64_t fp_dec2 = 0;
    std::vector<float> dec2;
    // the mode's entry: fast (fastest = false) or fastest
    std::vector<float> &lead_of(bool fastest) { return fastest ? lead2 : lead; }
    std::vector<float> &dec_of(bool fastest) { return fastest ? dec2 : dec; }
    uint64_t &fp_dec_of(bool fastest) { return fastest ? fp_dec2 : fp_dec; }
    int64_t &lead_seed_of(bool fastest) { return fastest ? lead2_seed : lead_seed; }
    bool has_kv() const { return Pv > 0 && !k.empty(); }

    bool load(const std::string &path) {
        File f;
        if (!f.open(path.c_str()) || !f.has("meta")) return false;
        const int32_t *m = (const int32_t *)f.get("meta").p;
        if (m[0] != 2) {
            if (m[0] == 1) fprintf(stderr, "[cache] %s is version 1 (old decoder state): made again\n", path.c_str());
            return false;
        }
        auto u64 = [&](int i) { return (uint64_t)(uint32_t)m[i] | (uint64_t)(uint32_t)m[i + 1] << 32; };
        Pv = m[1];
        kern = m[5];
        fp_cb0 = u64(6); fp_ad = u64(8); fp_dec = u64(10);
        ids.clear(); k.clear(); v.clear(); lead.clear(); dec.clear();
        if (f.has("cb0kv.k")) {
            const Tensor &tk = f.get("cb0kv.k"), &tv = f.get("cb0kv.v"), &ti = f.get("cb0kv.ids");
            k.assign((const float *)tk.p, (const float *)tk.p + tk.nbytes / 4);
            v.assign((const float *)tv.p, (const float *)tv.p + tv.nbytes / 4);
            ids.assign((const int32_t *)ti.p, (const int32_t *)ti.p + ti.nbytes / 4);
        } else Pv = 0;
        if (f.has("lead.lat")) {
            const Tensor &t = f.get("lead.lat");
            lead.assign((const float *)t.p, (const float *)t.p + t.nbytes / 4);
            const int32_t *s = (const int32_t *)f.get("lead.seed").p;
            lead_seed = (int64_t)((uint64_t)(uint32_t)s[0] | (uint64_t)(uint32_t)s[1] << 32);
        }
        if (f.has("dec.state")) {
            const Tensor &t = f.get("dec.state");
            dec.assign((const float *)t.p, (const float *)t.p + t.nbytes / 4);
        }
        lead2.clear(); dec2.clear();
        if (f.has("lead2.lat")) {
            const Tensor &t = f.get("lead2.lat");
            lead2.assign((const float *)t.p, (const float *)t.p + t.nbytes / 4);
            const int32_t *s = (const int32_t *)f.get("lead2.seed").p;
            lead2_seed = (int64_t)((uint64_t)(uint32_t)s[0] | (uint64_t)(uint32_t)s[1] << 32);
            const int32_t *m2 = (const int32_t *)f.get("meta2").p;
            fp_dec2 = (uint64_t)(uint32_t)m2[0] | (uint64_t)(uint32_t)m2[1] << 32;
        }
        if (f.has("dec2.state")) {
            const Tensor &t = f.get("dec2.state");
            dec2.assign((const float *)t.p, (const float *)t.p + t.nbytes / 4);
        }
        munmap((void *)f.base, f.size);
        return true;
    }
    bool save(const std::string &path, int64_t NL, int64_t nkv) const {
        OutFile of;
        int32_t m[12] = {2, (int32_t)Pv, (int32_t)NL, (int32_t)nkv, HD, (int32_t)kern};
        auto put64 = [&](int i, uint64_t x) { m[i] = (int32_t)(uint32_t)x; m[i + 1] = (int32_t)(uint32_t)(x >> 32); };
        put64(6, fp_cb0); put64(8, fp_ad); put64(10, fp_dec);
        of.i32("meta", m, {12});
        if (has_kv()) {
            of.f32("cb0kv.k", k.data(), {(uint64_t)NL, (uint64_t)nkv, (uint64_t)Pv, (uint64_t)HD});
            of.f32("cb0kv.v", v.data(), {(uint64_t)NL, (uint64_t)nkv, (uint64_t)Pv, (uint64_t)HD});
            of.i32("cb0kv.ids", ids.data(), {(uint64_t)Pv});
        }
        if (!lead.empty()) {
            of.f32("lead.lat", lead.data(), {(uint64_t)N_LEAD_LATENTS, 64});
            const int32_t s[2] = {(int32_t)(uint32_t)lead_seed, (int32_t)(uint32_t)((uint64_t)lead_seed >> 32)};
            of.i32("lead.seed", s, {2});
        }
        if (!dec.empty()) of.f32("dec.state", dec.data(), {(uint64_t)dec.size()});
        if (!lead2.empty()) {
            of.f32("lead2.lat", lead2.data(), {(uint64_t)N_LEAD_LATENTS_SHORT, 64});
            const int32_t s[2] = {(int32_t)(uint32_t)lead2_seed, (int32_t)(uint32_t)((uint64_t)lead2_seed >> 32)};
            of.i32("lead2.seed", s, {2});
            const int32_t m2[2] = {(int32_t)(uint32_t)fp_dec2, (int32_t)(uint32_t)(fp_dec2 >> 32)};
            of.i32("meta2", m2, {2});
        }
        if (!dec2.empty()) of.f32("dec2.state", dec2.data(), {(uint64_t)dec2.size()});
        const std::string tmp = path + ".part";
        return of.save(tmp.c_str()) && rename(tmp.c_str(), path.c_str()) == 0;
    }
};

// ---------------------------------------------------------------- one utterance: options and result
struct ChainOpts {
    bool fast = false;          // a lead start: start mode fast (else natural); with fastest: start mode fastest
    bool fastest = false;       // start mode fastest (fast is then true too): short lead codes, 1 lead latent, the header's pause slider
    bool vkv = true;            // the CB0 voice block from the voice cache (computed and kept there when missing)
    bool lead_cache = true;     // fast: the lead latents from the voice cache when it has them; else recorded there
    bool parallel = true;       // CB0 and adapter on their own threads (needs two pools; else in turn)
    bool dump = false;          // keep the logits and states of every code (gates)
    bool lead_zero = false;     // test only: zeros as the given lead latents
    bool first_short = false;   // first_segment "short" (start mode fast only): the first text piece cut short (split.h)
    const std::vector<int32_t> *header = nullptr;  // the request's own header ids (style sliders, turbo_speak header_ids) instead of the table's
    std::vector<int32_t> forced;  // forced codes (natural, sequential): the codes, the first the silence code
};

struct ChainRun {  // one utterance's result
    std::string text, language, end_reason;  // the cleaned text; "eos", "audio marker", "length", "stopped", "forced codes done"
    int64_t prompt_tokens = 0, prefilled = 0, codes = 0, steps = 0, frames = 0, latents = 0;
    double t_prefill = 0, t_vkv = 0, t_cb0 = 0, t_sample = 0, t_adapter = 0, t_prefix = 0, t_ad_wait = 0;  // seconds
    double t_first_lat = -1, t_first_state = -1, t_cb0_end = 0, wall = 0;  // from the start of run()
    double t_front = -1, t_first_code = -1;  // run(): the front end done (text cleaned, split, segment 0's prompt built); the first code the model sampled
    bool lead_given = false, lead_recorded = false, parallel = false;
    std::vector<int32_t> code_list, present, picks, ids, lpos;  // ids / lpos: segment 0's prompt
    std::vector<float> lat, lat_raw, logits, states;  // lat / lat_raw [T][64]; logits / states only with dump (one row per code)
    // several segments: the text pieces, per segment the codes (cumulative code counts before it: seg_b), its prompt,
    // the frames at which new adapter streams started (restart_at), the lookahead of the first window
    int64_t segments = 0, restarts = 0, look0 = 50;
    std::vector<std::string> seg_text;
    std::vector<int64_t> seg_codes, seg_b, restart_at;
    std::vector<std::vector<int32_t>> seg_ids, seg_lpos;
    std::vector<std::string> seg_end;
};

struct ThreadScope {  // calls the thread hook at the start and at the end of a run's thread
    const std::function<void(const char *, bool)> &h;
    const char *role;
    ThreadScope(const std::function<void(const char *, bool)> &h_, const char *r) : h(h_), role(r) { if (h) h(role, false); }
    ~ThreadScope() { if (h) h(role, true); }
};

// ---------------------------------------------------------------- the engine
struct Chain {
    static const int64_t LD = Adapter::LD;
    File f0, fv;
    FrontEnd fe;
    Model m0;
    Embed emb;
    Adapter ad;
    Options opt;
    Pool *pool_cb0 = nullptr, *pool_ad = nullptr;
    // optional: the CB0 prefill (and the voice block) on this pool, the decode steps on pool_cb0. For a placement that
    // gives CB0 one core and the adapter another: the adapter has nothing to do during the prefill, so the prefill can
    // use both (this pool's first cpu must be pool_cb0's; its other workers sleep once the prefill is done).
    Pool *pool_pf = nullptr;
    // Thread hooks: called on each of the run's threads once it is pinned (role "cb0", "adapter",
    // "chain" = both in turn, "final"), and after every CB0 decode step (role 0) and adapter frame (role 1) with its
    // seconds: thread priorities / performance hints and their reports are set outside the engine. Null: nothing.
    std::function<void(const char *, bool)> thread_hook;   // (role, false) at the start, (role, true) at the end of the thread
    std::function<void(int, double)> tick_hook;
    bool use_adapter = true, loaded = false;
    int64_t P = 0, Pl = 0, Pv = 0, max_tok = 0, max_len = 0;
    const int32_t *vcodes = nullptr;
    std::vector<int32_t> pc;    // the voice's prompt codes [P][2]
    std::vector<float> plat;    // its prompt latents in the adapter's scale [Pl][64]
    VoiceCache vc;
    std::string cache_path;     // "" : the cache lives in memory only
    uint64_t fp_cb0 = 0, fp_ad = 0;

    static bool exists(const std::string &p) { struct stat st; return stat(p.c_str(), &st) == 0 && st.st_size > 0; }
    // The files a load needs that are missing (empty: all there). No side effects.
    static std::vector<std::string> missing(const std::string &cb0, const std::string &adapter_dir, const std::string &voice) {
        std::vector<std::string> m;
        for (const std::string &p : {cb0, voice}) if (!exists(p)) m.push_back(p);
        if (adapter_dir != "-")
            for (const char *n : {"trunk.bin", "cond.bin", "misc.bin", "cb2.bin", "cb3.bin", "cb4.bin", "cb5.bin", "cb6.bin", "cb7.bin"})
                if (!exists(adapter_dir + "/" + n)) m.push_back(adapter_dir + "/" + n);
        return m;
    }
    float rope_pos(int64_t logical) const {
        const int64_t roff = fe.C("rope_offset"), pmax = fe.C("max_pos") - 1;
        return (float)std::min<int64_t>(std::max<int64_t>(logical + roff, 0), pmax);
    }
    int64_t nkv() const { return m0.nkv; }
    // placement.h: the pools are chosen after loading (auto placement); every model onto its pool
    void set_pools(Pool *pc_, Pool *pa_) {
        pool_cb0 = pc_;
        pool_ad = pa_;
        m0.pool = pc_;
        if (use_adapter) ad.set_pool(pa_);
    }
    // the passes the placement measures: a CB0 decode step's linears (7 of the layers, scaled) and an adapter frame's
    void bench_items(PlaceBench &b) {
        b.cb0.clear();
        b.ad.clear();
        bench_items_model(m0, b.cb0, 7);
        if (use_adapter) ad.bench_items(b.ad);
    }

    // Loads the CB0 model (+ front-end table), the adapter (adapter_dir "-": none) and the voice; computes the adapter's
    // voice prefix once; reads the voice cache (cache "" : none). pc / pa: the CB0 and the adapter pool (the same pool:
    // the parts run in turn). extra_tokens: decode capacity beyond the table's max_new_tokens (forced codes).
    // Returns "" or an error message.
    std::string load(const std::string &cb0, const std::string &adapter_dir, const std::string &voice, Pool *pc_, Pool *pa_,
                     const Options &o, const std::string &cache = "", int64_t extra_tokens = 0) {
        const std::vector<std::string> m = missing(cb0, adapter_dir, voice);
        if (!m.empty()) {
            std::string s = "missing file(s):";
            for (auto &x : m) s += " " + x;
            return s;
        }
        opt = o;
        pool_cb0 = pc_;
        pool_ad = pa_;
        use_adapter = adapter_dir != "-";
        if (!f0.open(cb0.c_str())) return "cannot read " + cb0 + " (not a TTLM file?)";
        if (!f0.has("frontend")) return cb0 + " has no front-end table (made by an old export_cb0.py?)";
        { const Tensor &t = f0.get("frontend"); fe.parse((const char *)t.p, t.nbytes); }
        if (!fv.open(voice.c_str())) return "cannot read the voice " + voice;
        if (!fv.has("prompt_codes") || !fv.has("prompt_lat")) return "the voice file " + voice + " lacks prompt_codes / prompt_lat";
        const Tensor &tvc = fv.get("prompt_codes"), &tvl = fv.get("prompt_lat");
        P = (int64_t)tvc.dims[0];
        Pl = (int64_t)tvl.dims[0];
        vcodes = (const int32_t *)tvc.p;
        if (tvc.dims[1] != 2 || tvl.dims[1] != 64) return "voice file: prompt_codes [P, 2], prompt_lat [Pl, 64] expected";
        if (P < 1 || P > Adapter::PMAX) return "the voice prompt has " + std::to_string(P) + " code frames (1.." + std::to_string(Adapter::PMAX) + ")";
        if (fe.S("force_first_silence") == 0) return "the table says force_first_silence 0: not supported";
        Pv = std::min<int64_t>(P, fe.C("voice_cap"));
        size_t hmax = 0;
        for (auto &h : fe.headers) hmax = std::max(hmax, h.second.size());
        hmax += 8;  // room for a request's slider tokens (7 sliders, one token each; header_ids)
        max_tok = (int64_t)fe.S("max_new_tokens");
        // the longest prompt (a segment k >= 1): voice, header, the previous piece and this one (each up to the merge limit
        // max_chars + 50), the next one's lookahead (50), 2 text markers, 3 leading spaces, "\n", PAD, the previous
        // segment's codes (at most max_new_tokens) and the audio marker; segment 0's: voice, header, piece + lookahead, PAD, lead codes
        max_len = Pv + (int64_t)hmax + 2 * (fe.C("max_chars") + 50) + 50 + 8 + max_tok + N_LEAD_CODES;
        m0.pool = pool_cb0;
        m0.opt = opt;
        m0.load(f0, max_len + std::max<int64_t>(max_tok, extra_tokens) + 8);
        if (opt.neon) m0.pack_all();
        if (m0.n_local != fe.C("n_local")) return "CB0 model n_local differs from its table";
        emb.load(f0, m0.H, fe.I("gpu_vocab_start"));
        fp_cb0 = file_fingerprint(f0);
        if (use_adapter) {
            ad.load(adapter_dir, pool_ad, opt);
            fp_ad = ad.model_fingerprint() ^ ad.steps_salt();   // lead latents depend on the flow head's step count
            plat.assign((size_t)Pl * LD, 0.f);
            const float *raw = (const float *)tvl.p;
            for (int64_t t = 0; t < Pl; t++)
                for (int64_t k = 0; k < LD; k++) plat[t * LD + k] = (raw[t * LD + k] - ad.lat_mean[k]) / ad.lat_scale;
            pc.assign(vcodes, vcodes + P * 2);
        }
        cache_path = cache;
        if (!cache_path.empty() && exists(cache_path)) {
            if (!vc.load(cache_path)) fprintf(stderr, "[cache] %s unreadable: ignored\n", cache_path.c_str());
            else check_cache();
        }
        loaded = true;
        return "";
    }
    // drops what in the cache does not fit this voice, model, adapter and kernels
    void check_cache() {
        if (vc.has_kv() && (vc.fp_cb0 != fp_cb0 || vc.kern != kernel_id(opt) || vc.ids != voice_ids() ||
                            vc.k.size() != (size_t)m0.NL * m0.nkv * Pv * HD)) {
            fprintf(stderr, "[cache] CB0 voice block made for another voice / model / kernels: recomputed when needed\n");
            vc.Pv = 0; vc.k.clear(); vc.v.clear(); vc.ids.clear();
        }
        if (!vc.lead.empty() && (!use_adapter || vc.fp_ad != fp_ad || vc.lead.size() != (size_t)N_LEAD_LATENTS * LD)) {
            fprintf(stderr, "[cache] lead latents made with another adapter: recorded again\n");
            vc.lead.clear(); vc.dec.clear();
        }
        if (!vc.lead2.empty() && (!use_adapter || vc.fp_ad != fp_ad || vc.lead2.size() != (size_t)N_LEAD_LATENTS_SHORT * LD)) {
            fprintf(stderr, "[cache] lead latent (fastest) made with another adapter: recorded again\n");
            vc.lead2.clear(); vc.dec2.clear();
        }
    }
    bool save_cache() const {
        if (cache_path.empty()) return true;
        const bool ok = vc.save(cache_path, m0.NL, m0.nkv);
        if (!ok) fprintf(stderr, "[cache] cannot write %s\n", cache_path.c_str());
        return ok;
    }
    size_t cb0_bytes() const { return f0.size; }
    // another placement for the next utterance: the CB0 model on c (its prefill on pf, or none), the adapter on a (the
    // same pool as c: in turn). Nothing may be running. The results do not depend on it (every row is independent of
    // the thread count and of M).
    void set_pools(Pool *c, Pool *a, Pool *pf) {
        pool_cb0 = c; pool_ad = a; pool_pf = pf;
        m0.pool = c;
        if (use_adapter) ad.set_pool(a);
    }
    std::vector<int32_t> voice_ids() const {
        std::vector<int32_t> v;
        const int32_t DC = (int32_t)fe.I("dc");
        for (int64_t u = 0; u < Pv; u++) v.push_back(DC + vcodes[2 * u]);
        return v;
    }

    // Measure 1: the CB0 voice block alone at positions 1..Pv (passes of 8), its keys before RoPE and its values kept
    // in vc (and the cache file). Runs on the calling thread with the CB0 pool. Returns the seconds it took.
    double make_vkv() {
        const double t0 = now_s();
        Pool *step_pool = m0.pool;
        if (pool_pf) m0.pool = pool_pf;
        const int64_t NL = m0.NL, nk = m0.nkv, H = m0.H;
        vc.Pv = Pv;
        vc.ids = voice_ids();
        vc.kern = kernel_id(opt);
        vc.fp_cb0 = fp_cb0;
        vc.k.assign((size_t)NL * nk * Pv * HD, 0.f);
        vc.v.assign((size_t)NL * nk * Pv * HD, 0.f);
        m0.kv_hook = [&](int64_t l, int64_t row, int64_t h, const float *k, const float *v) {
            if (row >= Pv) return;
            const size_t o = (((size_t)l * nk + h) * Pv + row) * HD;
            memcpy(vc.k.data() + o, k, HD * sizeof(float));
            memcpy(vc.v.data() + o, v, HD * sizeof(float));
        };
        std::vector<float> e((size_t)MB * H), pos(Pv);
        for (int64_t i = 0; i < Pv; i++) pos[i] = rope_pos(i + 1);
        for (int64_t i = 0; i < Pv;) {
            const int M = (int)std::min<int64_t>(MB, Pv - i);
            for (int m = 0; m < M; m++) emb.row(vc.ids[i + m], e.data() + (size_t)m * H);
            m0.step(e.data(), pos.data() + i, i, M);
            i += M;
        }
        m0.kv_hook = nullptr;
        m0.pool = step_pool;
        save_cache();
        return now_s() - t0;
    }
    // The cached voice block into the CB0 cache rows 0..Pv-1, its keys rotated to the request's positions pos[0..Pv).
    void put_vkv(const float *pos) {
        const int64_t NL = m0.NL, nk = m0.nkv;
        float cs[HD / 2], sn[HD / 2], kr[HD];
        for (int64_t j = 0; j < Pv; j++) {
            m0.rope_angles(pos[j], cs, sn);
            for (int64_t l = 0; l < NL; l++)
                for (int64_t h = 0; h < nk; h++) {
                    const size_t o = (((size_t)l * nk + h) * Pv + j) * HD;
                    memcpy(kr, vc.k.data() + o, sizeof kr);
                    rope(kr, cs, sn);
                    m0.write_kv(l, h, j, kr, vc.v.data() + o);
                }
        }
    }

    // language / tag (aliases, case) -> the header; the text -> the cleaned text (the whole request: it is split into the
    // segments by plan()). Returns "" or the message for the user.
    static const int64_t MAX_TOTAL_CHARS = 20000;  // a sanity limit (the server has none per request; each segment is <= 400)
    // The table's header for a language and tag (aliases, case): the tokens of "<|im_start|>LANGUAGE : TAG<|im_end|>\n"; fastest: with
    // the start mode fastest's slider tokens. Returns "" or the message for the user.
    std::string header_for(std::string &language, std::string &tag, const std::vector<int32_t> **hdr, bool fastest = false) const {
        for (auto &c : language) c = (char)tolower(c);
        for (auto &c : tag) c = (char)tolower(c);
        auto trim = [](std::string s) { size_t a = s.find_first_not_of(" \t\n"), b = s.find_last_not_of(" \t\n");
                                        return a == std::string::npos ? std::string() : s.substr(a, b - a + 1); };
        language = trim(language);
        tag = trim(tag);
        auto al = fe.alias.find(language);
        if (al != fe.alias.end()) language = al->second;
        const auto &hmap = fastest ? fe.headers_fastest : fe.headers;
        auto hit = hmap.find(language + " " + tag);
        if (hit == hmap.end())
            return fastest && fe.headers_fastest.empty() ? "start mode fastest: this cb0.bin has no fastest headers (export_cb0.py of phase C)"
                                                         : "unsupported language / tag: " + language + " : " + tag;
        *hdr = &hit->second;
        return "";
    }
    std::string check(const std::string &text, std::string &language, std::string &tag, std::vector<uint32_t> &seg,
                      const std::vector<int32_t> **hdr, bool fastest = false) const {
        const std::string he = header_for(language, tag, hdr, fastest);
        if (!he.empty()) return he;
        seg = fe.sanitize(utf8_decode(text));
        if (seg.empty()) return "nothing to say (the text is empty after cleaning)";
        if ((int64_t)seg.size() > MAX_TOTAL_CHARS)
            return "text too long: " + std::to_string(seg.size()) + " characters after cleaning, at most " + std::to_string(MAX_TOTAL_CHARS);
        return "";
    }

    // The request's segments (tontaube/main.py _prepare_streaming_request: split_long_text, merge_short_pieces; tontaube/direct/stream.py
    // generate: with a short first segment, first_segment_pieces) and the lookahead of the first window. first_short applies
    // in start mode fast only (the server refuses "short" with natural; fastest is not supported here).
    tsplit::Plan plan(const std::vector<uint32_t> &seg, bool fast, bool first_short) const {
        tsplit::SplitCfg c;
        c.max_chars = fe.C("max_chars");
        c.merged_max = c.max_chars + 50;
        c.short_first = first_short && fast;
        return tsplit::plan_text(tsplit::U(seg.begin(), seg.end()), c);
    }

    // The prompt of segment k of the plan (tontaube/inference.py _generate_semantic_segment, attempt 1; _text_window with the legacy
    // window, tokenize_text, _front_prompt_block): [voice codes][header][window][PAD], then
    //   segment 0: the lead codes (fast) or the forced silence code, their states come out of the prefill;
    //   segment k >= 1: the previous segment's codes (all of them, the lead included) and the audio marker.
    // The window: segment k - 1 (k >= 1), k, and the next one's first `look` characters (cut at a space), each with a leading
    // space except segment 0, joined by the text marker, "\n" after the request's last segment (also a cut lookahead).
    // lpos: the logical positions (front_prompt_positions + the shift of prefill_positions), pos: RoPE positions.
    // n_codes: the prompt's codes whose states the prefill delivers (0 for k >= 1).
    void prompt_seg(const tsplit::Plan &pl, size_t k, int64_t look, const std::vector<int32_t> &hdr, bool fast,
                    const std::vector<int32_t> &prev, std::vector<int32_t> &ids, std::vector<int64_t> &lpos,
                    std::vector<float> &pos, int64_t &n_codes, bool fastest = false) const {
        const LeadSpec ls = lead_spec(fastest);
        const int32_t DC = (int32_t)fe.I("dc"), PAD = (int32_t)fe.I("pad");
        const size_t n_seg = pl.pieces.size();
        ids = voice_ids();
        ids.insert(ids.end(), hdr.begin(), hdr.end());
        size_t w0 = k == 0 ? 0 : k - 1, w1 = std::min(k + 2, n_seg);
        if (look <= 0) w1 = std::min(w1, k + 1);
        for (size_t i = w0; i < w1; i++) {
            tsplit::U s = tsplit::strip(pl.pieces[i]);
            if (i > k && (int64_t)s.size() > look) {  // the lookahead
                const int64_t cut = tsplit::rfind(s, ' ', 0, look);
                s = cut > 0 ? tsplit::sub(s, 0, cut) : tsplit::sub(s, 0, look);
            }
            if (i > w0) ids.push_back((int32_t)fe.I("text_marker"));
            if (i > 0) ids.push_back(fe.char_id.at(' '));
            for (char32_t cp : s) ids.push_back(fe.char_id.at((uint32_t)cp));
            if (i == n_seg - 1) ids.push_back(fe.char_id.at('\n'));
        }
        ids.push_back(PAD);
        n_codes = 0;
        if (k == 0) {
            n_codes = fast ? ls.nc : 1;
            if (fast) for (int j = 0; j < ls.nc; j++) ids.push_back(DC + ls.codes[j]);
            else ids.push_back(DC + (int32_t)fe.S("silence_code"));  // the forced first code
        } else if (!prev.empty()) {
            for (int32_t c : prev) ids.push_back(DC + c);
            ids.push_back((int32_t)fe.I("audio_marker"));
        }
        positions(ids, lpos);
        pos.assign(ids.size(), 0.f);
        for (size_t i = 0; i < ids.size(); i++) pos[i] = rope_pos(lpos[i]);
    }

    // tontaube/model/positions.py front_prompt_positions + prefill_positions for the CB0 model (no codebook rows after the CB0 row,
    // no EOS in a prompt): voice block 1..P, text from P + 1 through the marker recurrence marker_pos = cur + max(n_text +
    // chunk_realign_offset, n_audio), PAD at P, the audio (and its markers) on the same segment starts; all shifted so that the
    // last prompt token's position is its sequence index (decode continues linearly from there).
    void positions(const std::vector<int32_t> &ids, std::vector<int64_t> &out) const {
        const int64_t n = (int64_t)ids.size(), off = fe.C("rope_offset");
        const int32_t dc = (int32_t)fe.I("dc"), pad = (int32_t)fe.I("pad"), tm = (int32_t)fe.I("text_marker"),
                      am = (int32_t)fe.I("audio_marker"), eos = (int32_t)fe.I("eos");
        std::vector<int64_t> p((size_t)n, 0);
        int64_t i = 0, prompt_len = 0;
        while (i < n && ids[i] >= dc) { p[i] = ++prompt_len; i++; }  // the voice block (one section: CB0)
        const int64_t content_base = 1 + prompt_len, pad_pos = content_base - 1;
        const int64_t text_start = i;
        while (i < n && ids[i] != pad) i++;
        const int64_t text_end = i;
        const int64_t audio_start = std::min(i + 1, n);
        int64_t j = audio_start;
        while (j < n && ids[j] != pad && ids[j] != eos) j++;
        const int64_t audio_end = j;
        std::vector<int64_t> text_len, audio_len;
        int64_t n_tm = 0, n_am = 0, len = 0;
        for (int64_t x = text_start; x < text_end; x++) {
            if (ids[x] == tm) { text_len.push_back(len); n_tm++; len = 0; } else len++;
        }
        text_len.push_back(len);
        len = 0;
        for (int64_t x = audio_start; x < audio_end; x++) {
            if (ids[x] == am) { audio_len.push_back(len); n_am++; len = 0; } else len++;
        }
        audio_len.push_back(len);
        const int64_t n_bounds = std::max(n_tm, n_am);
        std::vector<int64_t> starts, marks;
        int64_t cur = content_base;
        for (int64_t si = 0; si <= n_bounds; si++) {
            starts.push_back(cur);
            if (si < n_bounds) {
                const int64_t nt = si < (int64_t)text_len.size() ? text_len[si] : 0, na = si < (int64_t)audio_len.size() ? audio_len[si] : 0;
                const int64_t mp = cur + std::max(nt + off, na);
                marks.push_back(mp);
                cur = mp + 1;
            }
        }
        int64_t seg = 0, in_seg = 0;
        for (int64_t x = text_start; x < text_end; x++) {
            if (ids[x] == tm) { p[x] = marks[seg]; seg++; in_seg = 0; }
            else { p[x] = starts[seg] + in_seg; in_seg++; }
        }
        if (text_end < n) p[text_end] = pad_pos;
        seg = 0; in_seg = 0;
        int64_t last_audio = pad_pos;
        for (int64_t x = audio_start; x < audio_end; x++) {
            if (ids[x] == am) { p[x] = marks[seg]; last_audio = p[x]; seg++; in_seg = 0; }
            else { p[x] = starts[seg] + in_seg; last_audio = p[x]; in_seg++; }
        }
        const int64_t shift = (n - 1) - p[n - 1];
        out.assign((size_t)n, 0);
        for (int64_t x = 0; x < n; x++) out[x] = p[x] + shift;
        (void)last_audio;
    }

    // One utterance. on_latent(t, lat, raw, cached) for every latent t = 0, 1, .. in order (lat: the adapter's scale,
    // raw: VibeVoice scale = the decoder's input, [64] each; cached: a lead latent from the voice cache, whose audio is
    // in the cached decoder state). t is the request's global latent index (segment restarts of the adapter stream do not
    // show: one decoder stream, no gap or repeat). It is called on the adapter's thread. cancel() is polled before every CB0
    // pass / step and every adapter frame. Returns "" or an error message (r.end_reason "stopped" when cancelled).
    //
    // Several segments (the server's split, plan()): one CB0 call per segment as the server makes it (prompt_seg), one global
    // code counter; the adapter consumes the global code sequence. A segment k >= 1 registers a restart at r = ceil(b / 5) * 5
    // (b: the codes before the segment; none when r is not above the last registered one). The old adapter stream runs on,
    // into the segment's first frames, up to frame r (it reads out latent 3r/5 - 1); then the voice prefix is restored,
    // the frame counter, code sums, CB1 input and fed-back latent are zero, and frame r runs again as the new stream's frame
    // 0; the noise stays a function of (seed, global latent index): t_abs0 = 3r/5. The lead belongs to stream 0 (README).
    std::string run(const std::string &text, std::string language, std::string tag, int64_t seed, const ChainOpts &o,
                    const std::function<bool()> &cancel,
                    const std::function<void(int64_t, const float *, const float *, bool)> &on_latent, ChainRun &r) {
        r = ChainRun();
        if (!loaded) return "not loaded";
        const double t_start = now_s();
        std::vector<uint32_t> seg;
        const std::vector<int32_t> *hdrp = nullptr;
        const std::string err = check(text, language, tag, seg, &hdrp, o.fastest);
        if (!err.empty()) return err;
        if (o.header) hdrp = o.header;
        const LeadSpec ls = lead_spec(o.fastest);
        if (!o.forced.empty() && (o.fast || o.forced[0] != (int32_t)fe.S("silence_code")))
            return "forced codes: start mode natural, the first code the silence code";
        const tsplit::Plan pl = plan(seg, o.fast, o.first_short);
        const size_t nseg = pl.pieces.size();
        if (nseg == 0) return "nothing to say (the text is empty after cleaning)";
        if (!o.forced.empty() && nseg != 1) return "forced codes: one segment only";
        r.text = utf8_encode(seg);
        r.language = language;
        r.segments = (int64_t)nseg;
        r.look0 = pl.look0;
        for (const auto &p : pl.pieces) r.seg_text.push_back(utf8_encode(std::vector<uint32_t>(p.begin(), p.end())));

        const int64_t H = m0.H, NC = Adapter::NC, n_local = fe.C("n_local");
        const int32_t DC = (int32_t)fe.I("dc");
        // ---- sampler: the server's settings for CB0 (attempt 1 of every segment: the request's seed each time)
        const int NSEM = (int)n_local - 2;  // local ids: codes 0..16383, then EOS, audio marker
        auto global_id = [&](int local) { return local < NSEM ? DC + local : local == NSEM ? (int32_t)fe.I("eos") : (int32_t)fe.I("audio_marker"); };

        // ---- lead latents (fast): given from the voice cache, or computed here (and recorded)
        const bool give = use_adapter && o.fast && o.lead_cache && (vc.lead_of(o.fastest).size() == (size_t)ls.nl * LD || o.lead_zero);
        std::vector<float> lead_given;
        if (give) lead_given = o.lead_zero ? std::vector<float>((size_t)ls.nl * LD, 0.f) : vc.lead_of(o.fastest);
        r.lead_given = give;

        // ---- the adapter's side: frame g of the request, the stream's own frame counter s = g - r_cur
        const int64_t steps = use_adapter ? ad.steps : 2;
        std::vector<float> lg7((size_t)7 * NC), ns(LD), nf((size_t)(steps - 1) * LD), raw(LD);
        std::vector<char> have;
        int64_t n_out = 0;
        int64_t r_cur = 0;                // the current adapter stream's first global code frame (its t_abs0 = 3 r_cur / 5)
        std::deque<int64_t> resets;       // registered restarts not yet run (consumer side), increasing
        auto run_frame = [&](int64_t s, int code, bool pres, const float *state) {
            if (!use_adapter) return;
            const double ta = now_s();
            const int64_t t_abs0 = 3 * r_cur / 5;
            const int64_t t = s >= 1 ? readout_latent(s) : -1;  // local latent index
            const bool given = t >= 0 && r_cur == 0 && t < ls.nl && give;
            if (t >= 0 && !given) {
                frame_noise(seed, t_abs0 + t, ns.data());
                for (int i = 0; i < steps - 1; i++) step_noise(seed, t_abs0 + t, i, nf.data() + (size_t)i * LD);
            }
            int32_t pk[7];
            float mg[7], lt[64], ct[2048];
            const int64_t got_l = ad.frame(s, code, pres, state, nullptr, given ? lead_given.data() + t * LD : nullptr,
                                           t >= 0 ? ns.data() : nullptr, t >= 0 ? nf.data() : nullptr, pk, mg, lg7.data(),
                                           lt, ct, given);
            const int64_t got = got_l >= 0 ? t_abs0 + got_l : -1;
            if (s >= 1) r.picks.insert(r.picks.end(), pk, pk + 7);
            if (got >= 0) {
                if ((int64_t)r.lat.size() < (got + 1) * LD) { r.lat.resize((size_t)(got + 1) * LD, 0.f); have.resize(got + 1, 0); }
                memcpy(r.lat.data() + got * LD, lt, sizeof lt);
                have[got] = 1;
                if (r.t_first_lat < 0 && !given) r.t_first_lat = now_s() - t_start;
            }
            r.frames++;
            r.t_adapter += now_s() - ta;
            if (tick_hook) tick_hook(1, now_s() - ta);
            while (n_out < (int64_t)have.size() && have[n_out]) {  // in order (they come in order; this only makes sure)
                const float *l = r.lat.data() + n_out * LD;
                for (int64_t k = 0; k < LD; k++) raw[k] = l[k] * ad.lat_scale + ad.lat_mean[k];
                on_latent(n_out, l, raw.data(), give && n_out < ls.nl);
                n_out++;
            }
        };
        // frame g with its code (fed: a code frame of the request, not an absent frame past the end): after the frame that
        // ends an adapter stream (g == the next registered r) the next stream starts and frame g runs again as its frame 0
        auto frame = [&](int64_t g, int code, bool pres, const float *state, bool fed) {
            run_frame(g - r_cur, code, pres, state);
            if (use_adapter && fed && !resets.empty() && resets.front() == g) {
                resets.pop_front();
                if (!ad.restart()) { fprintf(stderr, "adapter restart: no voice prefix snapshot\n"); return; }
                r_cur = g;
                r.restarts++;
                r.restart_at.push_back(g);
                run_frame(0, code, pres, state);
            }
        };

        // ---- the queue between the CB0 part and the adapter part (parallel), or the adapter frame at once (in turn)
        struct Item { int64_t s; int code; bool present; bool boundary; std::vector<float> state; };  // boundary: s is a restart frame r
        std::mutex mu;
        std::condition_variable cv;
        std::deque<Item> queue;
        bool cb0_done = false;
        std::atomic<bool> abort_ad{false};
        const bool par = o.parallel && use_adapter && pool_cb0 != pool_ad && o.forced.empty();
        r.parallel = par;
        auto emit = [&](int64_t g, int code, bool pres, const float *state) {
            if (!par) { frame(g, code, pres, state, true); return; }
            Item it{g, code, pres, false, std::vector<float>(state, state + H)};
            { std::lock_guard<std::mutex> lk(mu); queue.push_back(std::move(it)); }
            cv.notify_one();
        };
        auto emit_restart = [&](int64_t rr) {  // registers a restart at frame rr (before the segment's first code is emitted)
            if (!use_adapter) return;
            if (!par) { resets.push_back(rr); return; }
            Item it{rr, 0, false, true, {}};
            { std::lock_guard<std::mutex> lk(mu); queue.push_back(std::move(it)); }
            cv.notify_one();
        };
        bool stopped = false;
        std::string cb0_err;
        int64_t g_code = 0;  // codes emitted so far (the request's global code counter)
        int64_t last_reset = 0;

        // ---- the CB0 part: voice block, then per segment: prompt, prefill, decode
        auto cb0_part = [&]() {
            Pool *step_pool = m0.pool;
            std::vector<int32_t> prev;  // the previous segment's codes (the lead included)
            for (size_t k = 0; k < nseg; k++) {
                const bool final = k + 1 == nseg;
                const double tp0 = now_s();
                std::vector<int32_t> ids;
                std::vector<int64_t> lpos;
                std::vector<float> pos;
                int64_t nc = 0;
                prompt_seg(pl, k, k == 0 ? pl.look0 : 50, *hdrp, o.fast, prev, ids, lpos, pos, nc, o.fastest);
                if (k == 0) r.t_front = now_s() - t_start;
                const int64_t n = (int64_t)ids.size();
                if (k == 0) { r.ids = ids; r.lpos.assign(lpos.begin(), lpos.end()); }
                r.seg_ids.push_back(ids);
                r.seg_lpos.emplace_back(lpos.begin(), lpos.end());
                r.prompt_tokens += n;
                if (n > max_len) { cb0_err = "prompt longer than the cache (internal error)"; return; }

                Cb0Sampler smp;
                smp.n = (int)n_local;
                smp.temp = (float)fe.S("temperature");
                smp.top_p = (float)fe.S("top_p");
                smp.top_k = (int)fe.S("top_k");
                smp.freq_pen = (float)fe.S("frequency_penalty");
                smp.bias.assign(n_local, 0.f);
                smp.counts.assign(n_local, 0.f);
                smp.z.resize(n_local);
                for (auto &b : fe.bias) smp.bias[b.first] += b.second;
                smp.stops = fe.stops;  // EOS and the audio marker: the sampling engine always stops at EOS (SeqSampling adds the
                                       // model's eos_id unless ignore_eos), stop_at_eos=final only drops it from the explicit list; a
                                       // segment that is not the last turns its EOS into the audio marker (its code list is the same)
                const int64_t remaining = std::max<int64_t>(0, max_tok - nc);  // the prompt's codes count (raw_accumulated)
                smp.min_tokens = (int)std::min<int64_t>(remaining, std::max<int64_t>(0, (int64_t)fe.S("min_tokens") - nc));
                smp.rng.seed((uint64_t)seed);
                auto is_stop = [&](int t) { for (int s : smp.stops) if (s == t) return true; return false; };

                if (k > 0) {  // the segment's restart: r = ceil(b / 5) * 5, b the codes before it
                    const int64_t rr = (g_code + 4) / 5 * 5;
                    r.seg_b.push_back(g_code);
                    if (rr > last_reset) { last_reset = rr; emit_restart(rr); }
                } else r.seg_b.push_back(0);

                if (pool_pf) m0.pool = pool_pf;
                int64_t i0 = 0;
                if (o.vkv) {
                    if (!vc.has_kv()) r.t_vkv += make_vkv();
                    put_vkv(pos.data());
                    i0 = Pv;
                }
                r.prefilled += n - i0;
                std::vector<float> e((size_t)MB * H), lg(n_local);
                std::vector<float> st((size_t)std::max<int64_t>(nc, 1) * H);  // final-norm states of the prompt's codes
                const int64_t nb = n - nc;  // the prompt's codes come in one last pass
                for (int64_t i = i0; i < nb;) {
                    if (cancel()) { stopped = true; m0.pool = step_pool; return; }
                    const int M = (int)std::min<int64_t>(MB, nb - i);
                    for (int m = 0; m < M; m++) emb.row(ids[i + m], e.data() + (size_t)m * H);
                    m0.step(e.data(), pos.data() + i, i, M);
                    i += M;
                }
                if (nc > 0) {
                    for (int64_t m = 0; m < nc; m++) emb.row(ids[nb + m], e.data() + (size_t)m * H);
                    m0.step(e.data(), pos.data() + nb, nb, (int)nc);
                    for (int64_t m = 0; m < nc; m++) rmsnorm(m0.X.data() + m * H, m0.norm, H, m0.eps, st.data() + m * H);
                }
                m0.head(lg.data());
                m0.pool = step_pool;
                r.t_prefill += now_s() - tp0;
                if (r.t_first_state < 0) r.t_first_state = now_s() - t_start;

                std::vector<int32_t> codes;  // this segment's codes
                int64_t j = -1;              // index of cur within the segment
                std::vector<float> cur_st;
                int cur = -1;
                bool has_cur = false, cur_has_state = true;
                if (nc > 0) {  // segment 0: the prompt's codes before the last: their frames at once (their states came out of the prefill)
                    for (int64_t m = 0; m + 1 < nc; m++) {
                        codes.push_back(ls.codes[m]);
                        r.code_list.push_back(ls.codes[m]);
                        r.present.push_back(1);
                        if (o.dump) r.states.insert(r.states.end(), st.data() + m * H, st.data() + (m + 1) * H);
                        emit(g_code++, ls.codes[m], true, st.data() + m * H);
                    }
                    cur_st.assign(st.data() + (nc - 1) * H, st.data() + nc * H);
                    cur = o.fast ? ls.codes[ls.nc - 1] : (int)fe.S("silence_code");
                    has_cur = true;
                    j = nc - 1;
                } else cur_st.assign((size_t)H, 0.f);
                std::string reason = "length";
                int64_t n_gen = 0, t_idx = n;  // t_idx: the sequence index of the next token fed
                for (;; ) {
                    if (cancel()) { stopped = true; return; }
                    if (has_cur) {
                        codes.push_back(cur);
                        r.code_list.push_back(cur);
                        r.present.push_back(cur_has_state ? 1 : 0);
                        if (o.dump) {
                            r.states.insert(r.states.end(), cur_st.begin(), cur_st.end());
                            r.logits.insert(r.logits.end(), lg.begin(), lg.end());
                        }
                    }
                    // the next token from the logits after cur (after the marker, for a segment k >= 1's first token)
                    const double ts = now_s();
                    int next;
                    bool stop = false;
                    if (!o.forced.empty()) {
                        if (j + 1 < (int64_t)o.forced.size()) next = o.forced[j + 1];
                        else { next = -1; stop = true; reason = "forced codes done"; }
                    } else {
                        next = smp.sample(lg.data(), (int)n_gen);
                        if (n_gen == 0 && r.t_first_code < 0) r.t_first_code = now_s() - t_start;
                        n_gen++;
                        if (is_stop(next) && n_gen >= smp.min_tokens) { stop = true; reason = next == NSEM && final ? "eos" : "audio marker"; }
                        else if (n_gen >= remaining) stop = true;  // max_tokens: this code is never fed back
                    }
                    r.t_sample += now_s() - ts;
                    if (has_cur) emit(g_code++, cur, cur_has_state, cur_st.data());
                    if (stop) {
                        if (o.forced.empty() && !is_stop(next) && next >= 0 && next < NSEM) {  // the length limit: last code, no state
                            codes.push_back(next);
                            r.code_list.push_back(next);
                            r.present.push_back(0);
                            if (o.dump) {
                                r.states.insert(r.states.end(), (size_t)H, 0.f);
                                r.logits.insert(r.logits.end(), (size_t)n_local, 0.f);
                            }
                            emit(g_code++, next, false, cur_st.data());
                        }
                        break;
                    }
                    // feed `next` back: its state (and the logits after it)
                    const double tc = now_s();
                    emb.row(global_id(next), e.data());
                    const float p = rope_pos(t_idx);
                    m0.step(e.data(), &p, t_idx, 1);
                    t_idx++;
                    rmsnorm(m0.hid, m0.norm, H, m0.eps, cur_st.data());
                    m0.head(lg.data());
                    r.t_cb0 += now_s() - tc;
                    if (tick_hook) tick_hook(0, now_s() - tc);
                    r.steps++;
                    cur = next;
                    cur_has_state = true;
                    has_cur = true;
                    j++;
                }
                r.seg_codes.push_back((int64_t)codes.size());
                r.seg_end.push_back(reason);
                r.end_reason = reason;
                prev = codes;
            }
            r.t_cb0_end = now_s() - t_start;
        };
        // ---- the adapter part (parallel): frames from the queue until the CB0 part is done and the queue empty
        auto ad_part = [&]() {
            for (;;) {
                Item it;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    const double w0 = now_s();
                    cv.wait(lk, [&]() { return !queue.empty() || cb0_done || abort_ad.load(); });
                    r.t_ad_wait += now_s() - w0;
                    if (abort_ad.load()) return;
                    if (queue.empty()) return;  // cb0_done
                    it = std::move(queue.front());
                    queue.pop_front();
                }
                if (cancel()) { abort_ad = true; return; }
                if (it.boundary) resets.push_back(it.s);
                else frame(it.s, it.code, it.present, it.state.data(), true);
            }
        };

        const double t_run = now_s();
        auto prefix = [&]() {  // the adapter's voice prefix (restored from its cache after the first time)
            if (!use_adapter) return;
            const double tq = now_s();
            ad.start(pc.data(), P, plat.data(), Pl, nullptr);
            r.t_prefix = now_s() - tq;
        };
        auto pin_to = [](Pool *p) { if (p && !p->cpus.empty()) Pool::pin(p->cpus[0]); };
        if (par) {
            std::thread tc([&]() {
                pin_to(pool_cb0);
                ThreadScope hs(thread_hook, "cb0");
                cb0_part();
                { std::lock_guard<std::mutex> lk(mu); cb0_done = true; }
                cv.notify_one();
            });
            std::thread ta([&]() {
                pin_to(pool_ad);
                ThreadScope hs(thread_hook, "adapter");
                prefix();
                ad_part();
            });
            tc.join();
            ta.join();
        } else {
            std::thread t1([&]() {
                pin_to(pool_cb0);
                ThreadScope hs(thread_hook, "chain");
                prefix();
                cb0_part();
            });
            t1.join();
        }
        if (!cb0_err.empty()) return cb0_err;
        if (stopped || abort_ad.load() || cancel()) { r.end_reason = "stopped"; r.wall = now_s() - t_run; return ""; }

        // finish: absent frames up to the last whole latent the codes cover (framing.n_code_positions(n_latents(K)))
        const int64_t K = (int64_t)r.code_list.size(), T = K * 1920 / 3200;
        const int64_t J = T > 0 ? readout_pos(T - 1) + 1 : 0;
        if (use_adapter && K < J) {
            std::vector<float> zero(H, 0.f);
            std::thread tf([&]() {
                pin_to(par ? pool_ad : pool_cb0);
                ThreadScope hs(thread_hook, "final");
                for (int64_t s = K; s < J && !cancel(); s++) frame(s, 0, false, zero.data(), false);
            });
            tf.join();
            if (cancel()) { r.end_reason = "stopped"; r.wall = now_s() - t_run; return ""; }
        }
        r.codes = K;
        r.latents = n_out;
        r.wall = now_s() - t_run;
        if (use_adapter && n_out < T) return "only " + std::to_string(n_out) + " of " + std::to_string(T) + " latents were produced";
        if (use_adapter) {
            r.lat.resize((size_t)T * LD);
            r.lat_raw.resize((size_t)T * LD);
            for (int64_t t = 0; t < T; t++)
                for (int64_t k = 0; k < LD; k++) r.lat_raw[t * LD + k] = r.lat[t * LD + k] * ad.lat_scale + ad.lat_mean[k];
            // the first fast request of the voice records its lead latents
            if (o.fast && o.lead_cache && !give && T >= ls.nl) {
                vc.lead_of(o.fastest).assign(r.lat.begin(), r.lat.begin() + ls.nl * LD);
                vc.lead_seed_of(o.fastest) = seed;
                vc.fp_ad = fp_ad;
                vc.dec_of(o.fastest).clear();  // the decoder state belongs to these latents: the caller records it again
                r.lead_recorded = true;
                save_cache();
            }
        }
        return "";
    }
};
