// libturbo_cpu: Turbo's CPU chain (text -> CB0 int4 -> adapter -> VibeVoice decoder -> 24 kHz PCM) as a shared library
// with a small C API, called from Python through ctypes (turbo/cpu/engine.py). This is turbo_dev's request without the
// command line: the same chain (chain.h), the same decoder thread (dec_feed.h: time-batched tdec_step_n), the same lead
// trim, end fade and headroom (pcm_out.h), the PCM handed to a callback as it is made instead of written to a file.
// Linked with turbo_dec.cpp (Flash's decoder, a unit of its own: the two engines must not meet, see turbo_dec.h).
//
// One engine = one CB0 model + one adapter + one decoder, each on its own thread pool, and one voice at a time (the
// chain's voice state is switched when a request names another voice). One request at a time per engine: a second
// turbo_speak returns -2 at once. A request runs on the calling thread (plus the chain's and the decoder's own threads);
// the PCM goes to sink.audio from the decoder's thread. Cancel: *sink.cancel != 0 is polled before every CB0 step and every
// adapter frame and before every decoder step; turbo_speak then returns 1 within one such step and nothing more goes out.
//
// Built with the flags of turbo_dev's chain unit (-std=c++17 -O3 -mf16c -mfma, no -march; the SIMD kernels are chosen at run
// time). That unit may use FMA / F16C anywhere, so the engine checks AVX2 + FMA + F16C + the OS's ymm state (CPUID, XGETBV)
// in turbo_cpu_missing() and in turbo_engine_create() before it runs any engine code, and says so instead of faulting.
#include "chain.h"
#include "dec_feed.h"
#include "pcm_out.h"

#include <atomic>
#include <memory>
#include <sstream>

#define TURBO_API extern "C" __attribute__((visibility("default")))

extern "C" {
typedef struct turbo_sink {
    void *user;
    void (*audio)(void *user, const float *x, int64_t n);   // float32, 24 kHz (48 kHz with the upsampler), headroom applied; x is valid during the call only
    const volatile int32_t *cancel;                          // optional: nonzero stops the request
} turbo_sink;
}

namespace {

struct Voice {
    uint64_t id = 0;
    std::vector<int32_t> codes;   // [P][2]
    std::vector<float> lat;       // [Pl][64], the VibeVoice scale
    int64_t P = 0, Pl = 0;
    std::string cache_path;       // the per-voice cache file (CB0 voice block, lead latents, decoder state); "" = memory only
};

std::atomic<uint64_t> g_voice_ids{1};

void put_err(char *err, int n, const std::string &s) {
    if (err && n > 0) snprintf(err, (size_t)n, "%s", s.c_str());
}
std::string jstr(const std::string &s) {
    std::string o = "\"";
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else if ((unsigned char)c < 0x20) o += ' '; else o += c; }
    return o + "\"";
}
std::string jnum(double v, const char *fmt = "%.1f") {
    if (v < 0 || !std::isfinite(v)) return "null";
    char b[64];
    snprintf(b, sizeof b, fmt, v);
    return b;
}
std::map<std::string, std::string> parse_opts(const char *s) {   // "key=value key=value"
    std::map<std::string, std::string> m;
    std::istringstream in(s ? s : "");
    std::string t;
    while (in >> t) {
        const size_t e = t.find('=');
        m[t.substr(0, e)] = e == std::string::npos ? "1" : t.substr(e + 1);
    }
    return m;
}
std::string cpu_model() {
    const std::string s = read_file("/proc/cpuinfo");
    size_t a = s.find("model name");
    if (a == std::string::npos) return "unknown";
    a = s.find(':', a);
    const size_t b = s.find('\n', a);
    return s.substr(a + 2, b - a - 2);
}

// The CPU features the engine needs, as a message ("" when all are there). TURBO_TEST_HIDE_CPU=avx2 pretends they are missing (tests).
std::string missing_features() {
    const char *hide = getenv("TURBO_TEST_HIDE_CPU");
    if ((hide && std::string(hide).find("avx2") != std::string::npos) || !cpu_features().avx2)
        return "this CPU (or the system running it) lacks AVX2, FMA or F16C with the 256-bit register state enabled, which the Turbo CPU engine needs "
               "(x86-64 CPUs since about 2013 (Intel Haswell) / 2015 (AMD Excavator, Zen) have them)";
    return "";
}

struct Engine {
    Chain ch;
    Pool pool_cb0, pool_ad;
    TurboDec *dec = nullptr;
    Options opt;
    bool two_pools = true;
    int cb0_threads = 1, ad_threads = 1, dec_threads = 1;
    int dec_batch = 3, dec_ramp = 0;    // latents per decoder pass (time batching, dec_feed.h); latents unbatched after the first sample
    bool dec_wait = true;
    bool has_bwe = false;               // the upsampler is loaded (a request may ask for 48 kHz)
    uint64_t fp_dec = 0;
    size_t state_n = 0;
    double headroom_db = DEFAULT_HEADROOM_DB, fade_ms = DEFAULT_FADE_MS;
    int lead_ms = DEFAULT_LEAD_MS;
    int64_t pv_cap = 0;                 // the voice block rows the CB0 cache was sized for (the first voice's)
    uint64_t cur_voice = 0;             // id of the voice the chain's voice state belongs to
    std::string cur_cache;
    std::vector<int32_t> cur_codes;     // the chain's vcodes point here
    std::string cpu, info, stats = "{}";
    std::mutex busy;
    ~Engine() { if (dec) tdec_destroy(dec); }

    // Makes `v` the chain's voice (prompt codes, latents in the adapter's scale, the voice's cache file). Not while a request runs.
    std::string use_voice(const Voice &v) {
        if (cur_voice == v.id && cur_cache == v.cache_path) return "";
        if (v.P < 1 || v.P > Adapter::PMAX) return "the voice has " + std::to_string(v.P) + " code frames (1.." + std::to_string(Adapter::PMAX) + ")";
        if ((int64_t)v.codes.size() != v.P * 2 || (int64_t)v.lat.size() != v.Pl * Chain::LD) return "voice: codes [P, 2] and latents [Pl, 64] expected";
        const int64_t pv = std::min<int64_t>(v.P, ch.fe.C("voice_cap"));
        if (pv > pv_cap) return "the voice has " + std::to_string(pv) + " code frames in its prompt block, more than the engine was sized for (" + std::to_string(pv_cap) +
                                "): start the engine with a voice of the full length";
        cur_codes = v.codes;
        ch.vcodes = cur_codes.data();
        ch.P = v.P;
        ch.Pl = v.Pl;
        ch.Pv = pv;
        ch.pc = v.codes;
        ch.plat.assign((size_t)v.Pl * Chain::LD, 0.f);
        for (int64_t t = 0; t < v.Pl; t++)
            for (int64_t k = 0; k < Chain::LD; k++) ch.plat[t * Chain::LD + k] = (v.lat[t * Chain::LD + k] - ch.ad.lat_mean[k]) / ch.ad.lat_scale;
        ch.vc = VoiceCache();
        ch.cache_path = v.cache_path;
        if (!ch.cache_path.empty() && Chain::exists(ch.cache_path)) {
            if (!ch.vc.load(ch.cache_path)) fprintf(stderr, "[cache] %s unreadable: ignored\n", ch.cache_path.c_str());
            else ch.check_cache();
        }
        if (ch.ad.voices.size() > 8) ch.ad.voices.clear();   // the adapter keeps a prefix snapshot per voice it has seen: not unbounded
        cur_voice = v.id;
        cur_cache = v.cache_path;
        return "";
    }
};

}  // namespace

// ---------------------------------------------------------------- the C API

// "" when this CPU can run the engine, else (return 1) why not, in err. Call it before anything else.
TURBO_API int turbo_cpu_missing(char *err, int n) {
    const std::string m = missing_features();
    if (m.empty()) return 0;
    put_err(err, n, m);
    return 1;
}

// Voices. turbo_voice_load: a .voice.bin (TTLM: prompt_codes int32 [P, 2], prompt_lat float32 [Pl, 64]); turbo_voice_create: the same
// from memory (a request's voice_tokens + voice_latents). cache_path: the voice's cache file ("" or null: memory only).
TURBO_API void *turbo_voice_create(const int32_t *codes, int64_t P, const float *latents, int64_t Pl, const char *cache_path, char *err, int n) {
    if (!codes || !latents || P < 1 || P > Adapter::PMAX || Pl < 0) { put_err(err, n, "the voice needs 1.." + std::to_string(Adapter::PMAX) + " code frames of two codes and their latents"); return nullptr; }
    std::unique_ptr<Voice> v(new Voice());
    v->id = g_voice_ids++;
    v->P = P;
    v->Pl = Pl;
    v->codes.assign(codes, codes + P * 2);
    v->lat.assign(latents, latents + Pl * 64);
    v->cache_path = cache_path ? cache_path : "";
    return v.release();
}
TURBO_API void *turbo_voice_load(const char *path, const char *cache_path, char *err, int n) {
    File f;
    if (!Chain::exists(path ? path : "") || !f.open(path)) { put_err(err, n, std::string("cannot read the voice ") + (path ? path : "")); return nullptr; }
    if (!f.has("prompt_codes") || !f.has("prompt_lat")) { put_err(err, n, std::string("the voice file ") + path + " lacks prompt_codes / prompt_lat"); munmap((void *)f.base, f.size); return nullptr; }
    const Tensor &tc = f.get("prompt_codes"), &tl = f.get("prompt_lat");
    if (tc.ndim != 2 || tl.ndim != 2 || tc.dims[1] != 2 || tl.dims[1] != 64) { put_err(err, n, "voice file: prompt_codes [P, 2], prompt_lat [Pl, 64] expected"); munmap((void *)f.base, f.size); return nullptr; }
    void *v = turbo_voice_create((const int32_t *)tc.p, (int64_t)tc.dims[0], (const float *)tl.p, (int64_t)tl.dims[0], cache_path, err, n);
    munmap((void *)f.base, f.size);
    return v;
}
TURBO_API void turbo_voice_destroy(void *v) { delete (Voice *)v; }

// Creates the engine. bwe_bin: the upsampler's weights (web/bwe.bin of the Flash release) or null/"" for none; with it a request may ask for 48 kHz.
// threads: {CB0, adapter, decoder} (the adapter 0: CB0 and adapter in turn on the CB0 pool). voice: a first voice
// (.voice.bin) to warm up with, or null; every request names its own voice anyway. opts: "kernel=avx2|avxvnni|avx512"
// (default: the CPU's best), "lead_ms=5" (< 0: no lead trim), "headroom_db=3.6", "fade_ms=15", "flow_steps=N", "dec_batch=3" (latents per decoder pass; 1 = one per call),
// "dec_ramp=0", "dec_wait=1". Returns null and sets err.
TURBO_API void *turbo_engine_create(const char *cb0, const char *adapter_dir, const char *vv_bin, const char *bwe_bin, const char *voice, const int32_t *threads,
                                    const char *opts, char *err, int n) {
    const std::string miss = missing_features();   // before any engine code runs
    if (!miss.empty()) { put_err(err, n, miss); return nullptr; }
    std::unique_ptr<Engine> e(new Engine());
    const auto o = parse_opts(opts);
    e->cb0_threads = std::max(1, threads[0]);
    e->two_pools = threads[1] > 0;
    e->ad_threads = std::max(0, threads[1]);
    e->dec_threads = std::max(1, threads[2]);
    cpu_defaults(e->opt);
    if (o.count("kernel") && !kernel_option(e->opt, o.at("kernel"))) { put_err(err, n, "unknown kernel " + o.at("kernel") + " (avx2, avxvnni, avx512)"); return nullptr; }
    if (o.count("dec_batch")) e->dec_batch = std::max(1, atoi(o.at("dec_batch").c_str()));
    if (o.count("dec_ramp")) e->dec_ramp = std::max(0, atoi(o.at("dec_ramp").c_str()));
    if (o.count("dec_wait")) e->dec_wait = atoi(o.at("dec_wait").c_str()) != 0;
    if (o.count("lead_ms")) e->lead_ms = atoi(o.at("lead_ms").c_str());
    if (o.count("headroom_db")) e->headroom_db = atof(o.at("headroom_db").c_str());
    if (o.count("fade_ms")) e->fade_ms = atof(o.at("fade_ms").c_str());
    cpu_resolve(e->opt, cpu_features(), false);
    for (const std::string &p : {std::string(vv_bin ? vv_bin : "")})
        if (!Chain::exists(p)) { put_err(err, n, "missing file: " + p); return nullptr; }
    e->pool_cb0.start(e->cb0_threads, {});
    Pool *pa = &e->pool_cb0;
    if (e->two_pools) { e->pool_ad.start(e->ad_threads, {}); pa = &e->pool_ad; }
    if (o.count("flow_steps")) e->ch.ad.flow_steps = atoi(o.at("flow_steps").c_str());
    // The CB0 cache is sized for the first voice's prompt block: load with a voice of the longest prompt (a file of zeros, deleted
    // after the load: the mapping stays), so that every real voice, whatever its length, fits.
    {
        const char *td = getenv("TMPDIR");
        std::string tp = std::string(td && *td ? td : "/tmp") + "/turbo-voice-XXXXXX";
        std::vector<char> tb(tp.begin(), tp.end());
        tb.push_back(0);
        const int fd = mkstemp(tb.data());
        if (fd < 0) { put_err(err, n, "cannot write a temporary file in " + std::string(td && *td ? td : "/tmp")); return nullptr; }
        close(fd);
        const int64_t P = Adapter::PMAX, Pl = P * 3 / 5;
        std::vector<int32_t> zc((size_t)P * 2, 0);
        std::vector<float> zl((size_t)Pl * 64, 0.f);
        OutFile of;
        of.i32("prompt_codes", zc.data(), {(uint64_t)P, 2});
        of.f32("prompt_lat", zl.data(), {(uint64_t)Pl, 64});
        const bool saved = of.save(tb.data());
        const std::string le = saved ? e->ch.load(cb0 ? cb0 : "", adapter_dir ? adapter_dir : "", tb.data(), &e->pool_cb0, pa, e->opt, "", 0)
                                     : "cannot write a temporary file";
        unlink(tb.data());
        if (!le.empty()) { put_err(err, n, le); return nullptr; }
    }
    std::string derr;
    e->dec = tdec_create(vv_bin, e->dec_threads, {}, &derr);
    if (!e->dec) { put_err(err, n, derr); return nullptr; }
    if (bwe_bin && *bwe_bin) {
        if (!tdec_bwe_load(e->dec, bwe_bin, &derr)) { put_err(err, n, derr); return nullptr; }
        e->has_bwe = true;
    }
    e->fp_dec = tdec_fingerprint(e->dec);
    e->state_n = tdec_state_size(e->dec);
    {   // the first call sets the decoder up
        std::vector<float> z(64 * (size_t)e->dec_batch, 0.f), a(TDEC_HOP * (size_t)e->dec_batch);
        tdec_reset(e->dec);
        tdec_step(e->dec, z.data(), a.data());
        tdec_step_n(e->dec, e->dec_batch, z.data(), a.data());   // sizes the work buffers for the largest group
        tdec_reset(e->dec);
    }
    e->pv_cap = e->ch.Pv;
    if (voice && *voice) {   // the first voice
        void *v = turbo_voice_load(voice, "", err, n);
        if (!v) return nullptr;
        const std::string ve = e->use_voice(*(Voice *)v);
        delete (Voice *)v;
        if (!ve.empty()) { put_err(err, n, ve); return nullptr; }
        e->cur_voice = 0;   // not a Voice of the caller's: the first turbo_speak sets its own
        e->ch.ad.start(e->ch.pc.data(), e->ch.P, e->ch.plat.data(), e->ch.Pl, nullptr);   // the adapter's voice prefix once (cached)
    }
    e->cpu = cpu_model();
    std::string j = "{";
    auto kv = [&](const char *k, const std::string &v) { if (j.size() > 1) j += ","; j += std::string("\"") + k + "\":" + v; };
    kv("rate", std::to_string(RATE)); kv("kernel", jstr(kernel_name(e->opt))); kv("decoder_kernel", jstr(tdec_kernel_name(e->dec)));
    kv("threads_cb0", std::to_string(e->cb0_threads)); kv("threads_adapter", std::to_string(e->two_pools ? e->ad_threads : 0));
    kv("threads_decoder", std::to_string(e->dec_threads)); kv("decoder_batch", std::to_string(e->dec_batch)); kv("upsampler", e->has_bwe ? "true" : "false"); kv("voice_frames", std::to_string(e->pv_cap));
    kv("lead_ms", std::to_string(e->lead_ms)); kv("headroom_db", jnum(e->headroom_db, "%.2f")); kv("cpu", jstr(e->cpu));
    kv("cb0_layers", std::to_string((long long)e->ch.m0.NL)); kv("adapter_mib", std::to_string(e->ch.ad.weight_bytes() >> 20));
    j += "}";
    e->info = j;
    return e.release();
}
TURBO_API const char *turbo_engine_info(void *h) { return ((Engine *)h)->info.c_str(); }
TURBO_API const char *turbo_engine_stats(void *h) { return ((Engine *)h)->stats.c_str(); }   // the last request's numbers (JSON; valid until the next request)
TURBO_API void turbo_engine_destroy(void *h) { delete (Engine *)h; }

// The upsampler over a whole signal at once (tests: a stream at 48 kHz must equal this over the same stream at 24 kHz). x: n samples at 24 kHz; out: 2 n samples
// are written (cap at least 2 n). Returns the number written, or -1 (no upsampler, busy, cap too small).
TURBO_API int64_t turbo_upsample(void *h, const float *x, int64_t n, float *out, int64_t cap) {
    Engine &d = *(Engine *)h;
    if (!d.has_bwe || cap < 2 * n || !d.busy.try_lock()) return -1;
    std::lock_guard<std::mutex> own(d.busy, std::adopt_lock);
    std::vector<float> o;
    tdec_bwe_reset(d.dec);
    tdec_bwe_push(d.dec, x, n, o);
    tdec_bwe_finish(d.dec, o);
    std::copy(o.begin(), o.end(), out);
    return (int64_t)o.size();
}

// The table's header ids for a language and tag (aliases, case; the tokens of "<|im_start|>LANGUAGE : TAG<|im_end|>\n", without slider tokens), written to
// out (cap ids). Returns their number (also when it is above cap: nothing is written then), or -1 with err set. The caller adds a request's slider tokens
// and passes the whole header as header_ids to turbo_speak.
TURBO_API int turbo_header_ids(void *h, const char *language, const char *tag, int32_t *out, int cap, char *err, int n) {
    Engine &d = *(Engine *)h;
    std::string lang = language ? language : "english", tg = tag ? tag : "conversational";
    const std::vector<int32_t> *hdr = nullptr;
    const std::string e = d.ch.header_for(lang, tg, &hdr, false);
    if (!e.empty()) { put_err(err, n, e); return -1; }
    if ((int)hdr->size() <= cap && out) std::copy(hdr->begin(), hdr->end(), out);
    return (int)hdr->size();
}

// One utterance. mode: 0 natural, 1 fast, 2 fastest (start modes); first_short: first_segment "short" (fast only). header_ids / n_header_ids: the
// request's own header (the style sliders' tokens are in it; see turbo_header_ids) instead of the table's; n_header_ids 0 = the table's (fastest: with its
// pause slider). out_rate: 24000, or 48000 through the upsampler (engine created with bwe_bin; the sink then gets 48 kHz samples, the stream's
// first ones about 80 ms later than at 24 kHz). Returns 0 done, 1 cancelled, -1 refused or failed (message in err), -2 the engine is busy with another request.
TURBO_API int turbo_speak(void *h, void *voice_h, const char *text, const char *language, const char *tag, int mode, int first_short, int64_t seed,
                          const int32_t *header_ids, int n_header_ids, int out_rate, const turbo_sink *sink, char *err, int n) {
    Engine &d = *(Engine *)h;
    if (!d.busy.try_lock()) { put_err(err, n, "the engine is busy: one request at a time per engine"); return -2; }
    std::lock_guard<std::mutex> own(d.busy, std::adopt_lock);
    auto stopped = [&]() { return sink->cancel && __atomic_load_n(sink->cancel, __ATOMIC_ACQUIRE) != 0; };
    if (out_rate != 24000 && out_rate != 48000) { put_err(err, n, "out_rate: 24000 or 48000"); return -1; }
    if (out_rate == 48000 && !d.has_bwe) { put_err(err, n, "48000 Hz needs the upsampler (the engine was created without bwe_bin)"); return -1; }
    const bool up = out_rate == 48000;
    if (voice_h) { const std::string ve = d.use_voice(*(Voice *)voice_h); if (!ve.empty()) { put_err(err, n, ve); return -1; } }

    const double t0 = now_s();
    Chain &ch = d.ch;
    ChainOpts co;
    co.fast = mode > 0;
    co.fastest = mode == 2;
    co.vkv = true;
    co.lead_cache = true;
    co.parallel = d.two_pools;
    co.first_short = first_short && co.fast;
    std::vector<int32_t> own_header;
    if (header_ids && n_header_ids > 0) {
        own_header.assign(header_ids, header_ids + n_header_ids);
        if (n_header_ids > 64) { put_err(err, n, "header_ids: at most 64 tokens"); return -1; }
        co.header = &own_header;
    }
    const LeadSpec ls = lead_spec(co.fastest);
    auto &vc_lead = ch.vc.lead_of(co.fastest);
    auto &vc_dec = ch.vc.dec_of(co.fastest);
    if (!vc_dec.empty() && (ch.vc.fp_dec_of(co.fastest) != d.fp_dec || vc_dec.size() != d.state_n)) vc_dec.clear();   // made with another decoder
    const bool lead_given = co.fast && vc_lead.size() == (size_t)ls.nl * 64;
    const bool lead_dec = lead_given && vc_dec.size() == d.state_n;
    const bool record_dec = co.fast && !lead_dec;
    if (lead_dec) tdec_load(d.dec, vc_dec.data()); else tdec_reset(d.dec);   // one stream state per request, never reset inside it

    LeadTrim trim;
    trim.reset(d.lead_ms);
    const float head_gain = (float)std::pow(10.0, -d.headroom_db / 20.0);
    std::vector<float> tb, pend, scaled;
    double t_first_lat = -1, t_first_dec = -1, t_first_pcm = -1, t_first_out = -1;
    std::vector<float> o48;
    if (up) tdec_bwe_reset(d.dec);
    int64_t n_out = 0;
    // The end fade belongs to the last samples of the stream, but the decoder cannot know which piece is the last: the chain learns the
    // number of latents only when the last of them is made. So the last fade_ms of the trimmed output wait for the next piece (never
    // more than that), and the end fade is applied to them when the request is over. Every earlier sample leaves with its piece.
    const int64_t HOLD = (int64_t)std::llround(d.fade_ms * RATE / 1000.0);
    auto emit = [&](const float *x, int64_t k) {   // gain, then out to the client
        if (k <= 0 || stopped()) return;
        if (t_first_pcm < 0) t_first_pcm = now_s() - t0;
        scaled.assign(x, x + k);
        for (float &v : scaled) v *= head_gain;
        n_out += k;
        if (up) {   // the upsampler sees exactly the 24 kHz stream a 24 kHz request would send
            o48.clear();
            tdec_bwe_push(d.dec, scaled.data(), k, o48);
            if (!o48.empty()) { if (t_first_out < 0) t_first_out = now_s() - t0; sink->audio(sink->user, o48.data(), (int64_t)o48.size()); }
        } else {
            if (t_first_out < 0) t_first_out = t_first_pcm;
            sink->audio(sink->user, scaled.data(), k);
        }
    };
    auto hold = [&](const std::vector<float> &v) {   // trimmed samples: all but the last HOLD go out now
        pend.insert(pend.end(), v.begin(), v.end());
        if ((int64_t)pend.size() > HOLD) {
            const int64_t k = (int64_t)pend.size() - HOLD;
            emit(pend.data(), k);
            pend.erase(pend.begin(), pend.begin() + k);
        }
    };
    auto out = [&](const float *x, int64_t k) {   // one decoded piece
        if (t_first_dec < 0 && k > 0) t_first_dec = now_s() - t0;
        trim.push(x, k, tb);
        hold(tb);
    };

    // ---- the decoder thread (dec_feed.h, as turbo_dev): latents from the chain in time-batched passes (bit-identical to one per call)
    DecFeed feed;
    feed.dec = d.dec;
    feed.batch = d.dec_batch; feed.ramp = d.dec_ramp; feed.wait = d.dec_wait;
    feed.lead_dec = lead_dec; feed.record = record_dec; feed.fast = co.fast; feed.lead = ls.nl;
    // "the first sample has left": at 48 kHz the upsampler holds the first piece back (its look-ahead), so the decoder stays at one latent per pass
    // until the first 48 kHz sample is out, not just the first 24 kHz one
    std::thread dec([&]() { feed.run(out, [&]() { return (up ? t_first_out : t_first_pcm) >= 0; }, stopped); });
    auto on_latent = [&](int64_t, const float *, const float *raw, bool cached) {
        if (cached && lead_dec) return;  // its audio is in the decoder's cached state
        if (t_first_lat < 0) t_first_lat = now_s() - t0;
        feed.push(raw);
    };
    const double t_before = now_s() - t0;
    ChainRun cr;
    const std::string e = ch.run(text ? text : "", language ? language : "english", tag ? tag : "conversational", seed, co, [&]() { return stopped(); }, on_latent, cr);
    feed.finish();
    dec.join();
    const double t_dec_busy = feed.busy_s;
    const int64_t n_dec = feed.n_latents;
    std::vector<float> &rec_state = feed.rec_state;
    if (!e.empty()) { put_err(err, n, e); return -1; }
    if (stopped()) { d.stats = "{\"cancelled\":true}"; return 1; }
    // the end of the stream: the lead trim's held samples, if no sound came (the server's flush), then the end fade on the tail
    if (!trim.done) { std::vector<float> rest; trim.flush(rest); pend.insert(pend.end(), rest.begin(), rest.end()); }
    end_fade(pend.data(), (int64_t)pend.size(), d.fade_ms);
    emit(pend.data(), (int64_t)pend.size());
    if (up && !stopped()) {   // the upsampler's look-ahead: the last 48 kHz samples
        o48.clear();
        tdec_bwe_finish(d.dec, o48);
        if (!o48.empty()) { if (t_first_out < 0) t_first_out = now_s() - t0; sink->audio(sink->user, o48.data(), (int64_t)o48.size()); }
    }
    const double wall = now_s() - t0;
    if (stopped()) { d.stats = "{\"cancelled\":true}"; return 1; }
    if (record_dec && rec_state.size() == d.state_n && vc_lead.size() == (size_t)ls.nl * 64) {   // the decoder state after the lead latents, for the voice cache
        vc_dec.swap(rec_state);
        ch.vc.fp_dec_of(co.fastest) = d.fp_dec;
        ch.save_cache();
    }

    const double audio_s = n_out / (double)RATE;
    const size_t chars = utf8_decode(text ? text : "").size();
    std::string j = "{";
    auto kv = [&](const char *k, const std::string &v) { if (j.size() > 1) j += ","; j += std::string("\"") + k + "\":" + v; };
    static const char *MODE[] = {"natural", "fast", "fastest"};
    kv("mode", jstr(MODE[std::max(0, std::min(2, mode))])); kv("seed", std::to_string(seed));
    kv("chars", std::to_string(chars)); kv("segments", std::to_string(cr.segments));
    kv("ttfa_ms", jnum(t_first_out * 1e3)); kv("ttfa_24k_ms", jnum(t_first_pcm * 1e3)); kv("sample_rate", std::to_string(out_rate)); kv("total_s", jnum(wall, "%.3f")); kv("audio_s", jnum(audio_s, "%.3f"));
    kv("rtf", jnum(audio_s > 0 ? wall / audio_s : -1, "%.4f")); kv("pcm_samples", std::to_string(n_out));
    kv("threads_cb0", std::to_string(d.cb0_threads)); kv("threads_adapter", std::to_string(d.two_pools ? d.ad_threads : 0)); kv("threads_decoder", std::to_string(d.dec_threads));
    kv("stage_front_ms", jnum((t_before + cr.t_front) * 1e3)); kv("stage_first_cb0_code_ms", jnum((t_before + cr.t_first_code) * 1e3));
    kv("stage_first_latent_ms", jnum(t_first_lat * 1e3)); kv("stage_first_decoded_ms", jnum(t_first_dec * 1e3));
    kv("lead_cached", lead_given ? "true" : "false"); kv("lead_decoder_state_cached", lead_dec ? "true" : "false");
    kv("lead_skipped_latents", std::to_string(lead_dec ? ls.nl : 0));
    kv("codes", std::to_string(cr.codes)); kv("latents", std::to_string(cr.latents)); kv("end", jstr(cr.end_reason));
    kv("prompt_tokens", std::to_string(cr.prompt_tokens)); kv("prefilled_tokens", std::to_string(cr.prefilled));
    kv("cb0_prefill_s", jnum(cr.t_prefill, "%.3f")); kv("cb0_steps_s", jnum(cr.t_cb0, "%.3f")); kv("adapter_s", jnum(cr.t_adapter + cr.t_prefix, "%.3f"));
    kv("decoder_busy_s", jnum(t_dec_busy, "%.3f")); kv("decoder_ms_per_latent", jnum(n_dec ? 1e3 * t_dec_busy / n_dec : -1, "%.2f"));
    kv("decoder_passes", std::to_string(feed.n_passes)); kv("decoder_batch", std::to_string(d.dec_batch));
    kv("kernel", jstr(kernel_name(d.opt))); kv("decoder_kernel", jstr(tdec_kernel_name(d.dec)));
    j += "}";
    d.stats = j;
    return 0;
}
