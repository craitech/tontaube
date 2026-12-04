// turbo_dev: Turbo's complete CPU chain on x86 for the benchmark and the gates: text -> CB0 (int4) -> adapter ->
// VibeVoice decoder (Flash's VVDec, turbo_dec.cpp) -> PCM, with the server's start modes (natural / fast / fastest), the
// server's lead trim, end fade and headroom (pcm_out.h), and the timing of every request inside the binary (one JSON
// line per request). The engine is chain.h; the decoder thread decodes the latents as they arrive, one at a time at the start and then
// in groups (below; VVDec is exact per latent, so the grouping changes no sample); the decoder state after the lead latents of the
// start modes fast / fastest is cached per voice (VoiceCache version 2: one float block of tdec_save()).
//
// Time-batched decoder: the decoder thread decodes up to --dec-batch T latents per weight pass (tdec_step_n, bit-identical
// to one latent at a time), because the decoder is memory-bandwidth bound next to CB0 and the adapter. Latents are decoded one
// at a time until the first sample of the request has left (first audio does not wait for a group; in natural mode the first
// latents are silence the lead trim holds back) and --dec-ramp more after that (default 0); then it waits for T latents (the
// end of the stream decodes what is left). With --dec-wait 0 it takes whatever is queued, up to T (which hardly ever batches:
// the decoder is faster than the chain's latents come in).
// The lead latents of fast / fastest (decoded only to build the cached state) are one group that ends exactly at the lead.
//
//   turbo_dev cb0.bin ADAPTER_DIR voice.bin --decoder vv.bin
//            --text-file FILE [--text-file FILE2 ...]        the texts (ids = file stems), each is one cell per mode
//            [--text "..."]                                  one text with the id "text"
//            [--modes natural,fast,fastest] [--first-segment full|short] [--language english] [--tag conversational]
//            [--warm 1] [--reps 10] [--seed 1000]            per cell: --warm unscored requests, then --reps measured ones
//                                                            (seeds seed, seed + 1, ..; the warm-up's seed is seed - 1)
//            [--cb0-threads A --ad-threads B | --threads N]  CB0 and adapter on their own pools (parallel), or in turn on N
//            [--dec-threads C]                               the decoder's pool (own thread); default 1
//            [--dec-batch T] [--dec-ramp K] [--dec-wait 0|1] latents per decoder pass (default 3; 1 = one per call), K latents
//                                                            unbatched after the first sample left (default 0), wait for T latents (default 1)
//            [--cb0-cpus a,b --ad-cpus c --dec-cpus d]       pin them (optional); --pf-cpus a,b: the CB0 prefill on its own pool
//            [--cache FILE]                                  the voice cache (CB0 voice block, lead latents, decoder state)
//            [--json FILE] [--wav-dir DIR] [--dump-dir DIR]  JSON lines (also on stdout), the first measured request's WAV,
//                                                            its latents (raw f32), untrimmed decoded audio and final PCM (raw f32)
//            [--dump-all]                                    dump every request, not only the first measured one: files
//                                                            STEM.r<rep>.* (rep -1.. for warm-ups)
//            [--no-trim] [--no-fade] [--headroom-db 3.6] [--flow-steps N] [--kernel K] [--lead-ms 5]
// Timing: t0 = the request's text received (before the front end). Every time in the JSON line is measured from it.
#include "chain.h"
#include "dec_feed.h"
#include "pcm_out.h"

#include <sys/stat.h>

static void parse_cpus(const std::string &v, std::vector<int> &out) {
    size_t p = 0;
    while (p < v.size()) { out.push_back(atoi(v.c_str() + p)); p = v.find(',', p); if (p == std::string::npos) break; p++; }
}
static void set_affinity(const std::vector<int> &cpus) {
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) CPU_SET(c, &set);
    sched_setaffinity(0, sizeof(set), &set);
}
static std::string jstr(const std::string &s) {
    std::string o = "\"";
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else if ((unsigned char)c < 0x20) o += ' '; else o += c; }
    return o + "\"";
}
static std::string jnum(double v, const char *fmt = "%.1f") {
    if (v < 0 || !std::isfinite(v)) return "null";
    char b[64];
    snprintf(b, sizeof b, fmt, v);
    return b;
}
static std::string cpu_model() {
    std::string s = read_file("/proc/cpuinfo");
    if (const char *e = getenv("TTS1_CPU_NAME")) return e;   // arm /proc/cpuinfo has no model name: the harness says it
    size_t a = s.find("model name");
    if (a == std::string::npos) a = s.find("Hardware");
    if (a == std::string::npos) return "unknown";
    a = s.find(':', a);
    size_t b = s.find('\n', a);
    std::string m = s.substr(a + 2, b - a - 2);
    return m;
}

struct Dev {
    Chain ch;
    TurboDec *dec = nullptr;
    uint64_t fp_dec = 0;
    size_t state_n = 0;
    Options opt;
    bool two_pools = false;
    int cb0_threads = 0, ad_threads = 0, dec_threads = 1;
    int dec_batch = 3, dec_ramp = 0;
    bool dec_wait = true;
    std::vector<int> dec_cpus;
    std::string language = "english", tag = "conversational";
    double headroom_db = DEFAULT_HEADROOM_DB, fade_ms = DEFAULT_FADE_MS;
    int lead_ms = DEFAULT_LEAD_MS;     // STREAM_MODEL_LEAD_MS; < 0: no trim
    bool fade = true;
    std::string cpu;
    std::string s_cb0, s_ad, s_pf, s_dec;   // placement as given (for the JSON line)
};

struct Req {
    std::string id, text;
    int mode = 1;  // 0 natural, 1 fast, 2 fastest
    bool first_short = false, warmup = false;
    int rep = 0;
    int64_t seed = 1000;
};
static const char *MODE[] = {"natural", "fast", "fastest"};

struct ReqRes {
    std::string json, err;
    std::vector<float> pcm, dec_raw, lat_raw;
};

static ReqRes run_request(Dev &d, const Req &q) {
    ReqRes R;
    const double t0 = now_s();   // the text is received
    struct timespec ts_unix; clock_gettime(CLOCK_REALTIME, &ts_unix);   // wall clock of the request start
    Chain &ch = d.ch;
    ChainOpts co;
    co.fast = q.mode > 0;
    co.fastest = q.mode == 2;
    co.vkv = true;
    co.lead_cache = true;
    co.parallel = d.two_pools;
    co.first_short = q.first_short && co.fast;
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
    std::vector<float> &pcm = R.pcm;
    std::vector<std::pair<double, int64_t>> arrivals;   // (time, samples out so far) per piece of output
    double t_first_lat = -1, t_first_dec = -1, t_first_pcm = -1;
    std::vector<float> tb, pend;
    // The end fade belongs to the last samples of the stream, but the decoder cannot know which piece is the last one: the
    // chain learns the number of latents only when the last of them is made (a race an earlier version lost now and then:
    // the fade was skipped). So the last fade_ms of the trimmed output wait here for the next piece, and the end fade is
    // applied to them when the request is over. Nothing else waits: every earlier sample leaves with its piece.
    const int64_t HOLD = d.fade ? (int64_t)std::llround(d.fade_ms * RATE / 1000.0) : 0;
    auto emit = [&](const float *x, int64_t n) {   // gain, then out to the client
        if (n <= 0) return;
        const double tn = now_s() - t0;
        if (t_first_pcm < 0) t_first_pcm = tn;
        const size_t o = pcm.size();
        pcm.insert(pcm.end(), x, x + n);
        for (size_t i = o; i < pcm.size(); i++) pcm[i] *= head_gain;
        arrivals.emplace_back(tn, (int64_t)pcm.size());
    };
    auto hold = [&](const std::vector<float> &v) {   // trimmed samples: all but the last HOLD go out now
        pend.insert(pend.end(), v.begin(), v.end());
        if ((int64_t)pend.size() > HOLD) {
            const int64_t k = (int64_t)pend.size() - HOLD;
            emit(pend.data(), k);
            pend.erase(pend.begin(), pend.begin() + k);
        }
    };
    auto out = [&](const float *x, int64_t n) {   // one decoded piece
        if (t_first_dec < 0 && n > 0) t_first_dec = now_s() - t0;
        R.dec_raw.insert(R.dec_raw.end(), x, x + n);
        trim.push(x, n, tb);
        hold(tb);
    };

    // ---- the decoder thread (dec_feed.h): latents from the chain, up to dec_batch per weight pass (bit-identical to one per call)
    DecFeed feed;
    feed.dec = d.dec;
    feed.batch = d.dec_batch; feed.ramp = d.dec_ramp; feed.wait = d.dec_wait;
    feed.lead_dec = lead_dec; feed.record = record_dec; feed.fast = co.fast; feed.lead = ls.nl;
    std::thread dec([&]() {
        set_affinity(d.dec_cpus);
        feed.run(out, [&]() { return t_first_pcm >= 0; }, []() { return false; });
    });
    auto on_latent = [&](int64_t, const float *, const float *raw, bool cached) {
        R.lat_raw.insert(R.lat_raw.end(), raw, raw + 64);
        if (cached && lead_dec) return;  // its audio is in the decoder's cached state
        if (t_first_lat < 0) t_first_lat = now_s() - t0;
        feed.push(raw);
    };
    const double t_before = now_s() - t0;   // from the text to the chain's start
    ChainRun cr;
    const std::string e = ch.run(q.text, d.language, d.tag, q.seed, co, []() { return false; }, on_latent, cr);
    feed.finish();
    dec.join();
    const double t_dec_busy = feed.busy_s;
    const int64_t n_dec = feed.n_latents, n_pass = feed.n_passes;
    std::vector<float> &rec_state = feed.rec_state;
    // the end of the stream: the lead trim's held samples, if no sound came (the server's flush), then the end fade on the tail
    if (!trim.done) { std::vector<float> rest; trim.flush(rest); pend.insert(pend.end(), rest.begin(), rest.end()); }
    if (d.fade) end_fade(pend.data(), (int64_t)pend.size(), d.fade_ms);
    emit(pend.data(), (int64_t)pend.size());
    const double wall = now_s() - t0;
    if (!e.empty()) { R.err = e; return R; }
    if (record_dec && rec_state.size() == d.state_n && vc_lead.size() == (size_t)ls.nl * 64) {   // the decoder state after the lead latents, for the voice cache
        vc_dec.swap(rec_state);
        ch.vc.fp_dec_of(co.fastest) = d.fp_dec;
        ch.save_cache();
    }

    // ---- first sound: the first 10 ms window (5 ms hop) of the output with RMS >= -40 dBFS (Artificial Analysis rule, as the server's
    // sse_client.first_sound_ms); "produced": the time of the piece of output that holds its first sample; "play": the later of that
    // and TTFA + the position in the stream (a listener who starts with the first sample)
    double t_sound = -1, t_sound_play = -1, sound_at_s = -1;
    {
        const int64_t W = 240, HP = 120;
        const double thr = std::pow(10.0, -40.0 / 20.0);
        int64_t at = -1;
        for (int64_t s = 0; s + W <= (int64_t)pcm.size(); s += HP) {
            double a = 0;
            for (int64_t i = 0; i < W; i++) a += (double)pcm[s + i] * pcm[s + i];
            if (std::sqrt(a / W) >= thr) { at = s; break; }
        }
        if (at >= 0) {
            for (auto &a : arrivals) if (a.second > at) { t_sound = a.first; break; }
            sound_at_s = (double)at / RATE;
            t_sound_play = std::max(t_sound, t_first_pcm + sound_at_s);
        }
    }
    const double audio_s = pcm.size() / (double)RATE;
    const double dec_audio_s = (n_dec + (lead_dec ? ls.nl : 0)) * (double)TDEC_HOP / RATE;
    const size_t chars = utf8_decode(q.text).size();
    const int thr_total = (d.two_pools ? d.cb0_threads + d.ad_threads : d.cb0_threads) + d.dec_threads;
    std::string j = "{";
    auto kv = [&](const char *k, const std::string &v) { if (j.size() > 1) j += ","; j += std::string("\"") + k + "\":" + v; };
    kv("text_id", jstr(q.id)); kv("mode", jstr(MODE[q.mode])); kv("language", jstr(d.language)); kv("tag", jstr(d.tag));
    kv("first_segment", jstr(co.first_short ? "short" : "full")); kv("seed", std::to_string(q.seed)); kv("unix_start_s", jnum((double)ts_unix.tv_sec + ts_unix.tv_nsec * 1e-9, "%.3f"));
    kv("warmup", q.warmup ? "true" : "false"); kv("rep", std::to_string(q.rep));
    kv("chars", std::to_string(chars)); kv("segments", std::to_string(cr.segments));
    kv("ttfa_ms", jnum(t_first_pcm * 1e3)); kv("first_sound_ms", jnum(t_sound * 1e3)); kv("first_sound_play_ms", jnum(t_sound_play * 1e3));
    kv("sound_at_s", jnum(sound_at_s, "%.3f"));
    kv("total_s", jnum(wall, "%.3f")); kv("audio_s", jnum(audio_s, "%.3f")); kv("rtf", jnum(audio_s > 0 ? wall / audio_s : -1, "%.4f"));
    kv("xrt", jnum(audio_s > 0 ? audio_s / wall : -1, "%.3f")); kv("chars_per_s", jnum(chars / wall, "%.2f"));
    kv("threads_total", std::to_string(thr_total)); kv("threads_cb0", std::to_string(d.cb0_threads));
    kv("threads_adapter", std::to_string(d.two_pools ? d.ad_threads : 0)); kv("threads_decoder", std::to_string(d.dec_threads));
    kv("parallel", d.two_pools ? "true" : "false");
    kv("cpus_cb0", jstr(d.s_cb0)); kv("cpus_adapter", jstr(d.s_ad)); kv("cpus_prefill", jstr(d.s_pf)); kv("cpus_decoder", jstr(d.s_dec));
    kv("stage_front_ms", jnum((t_before + cr.t_front) * 1e3)); kv("stage_first_cb0_state_ms", jnum((t_before + cr.t_first_state) * 1e3));
    kv("stage_first_cb0_code_ms", jnum((t_before + cr.t_first_code) * 1e3)); kv("stage_first_latent_ms", jnum(t_first_lat * 1e3));
    kv("stage_first_decoded_ms", jnum(t_first_dec * 1e3));
    kv("decoded_audio_s", jnum(dec_audio_s, "%.3f")); kv("pcm_samples", std::to_string(pcm.size()));
    kv("lead_trim_ms_kept", std::to_string(d.lead_ms));
    kv("lead_cached", lead_given ? "true" : "false"); kv("lead_decoder_state_cached", lead_dec ? "true" : "false");
    kv("lead_skipped_latents", std::to_string(lead_dec ? ls.nl : 0)); kv("tail_hold_samples", std::to_string(HOLD));
    kv("codes", std::to_string(cr.codes)); kv("latents", std::to_string(cr.latents)); kv("end", jstr(cr.end_reason));
    kv("prompt_tokens", std::to_string(cr.prompt_tokens)); kv("prefilled_tokens", std::to_string(cr.prefilled));
    kv("cb0_prefill_s", jnum(cr.t_prefill, "%.3f")); kv("cb0_steps_s", jnum(cr.t_cb0, "%.3f")); kv("adapter_s", jnum(cr.t_adapter + cr.t_prefix, "%.3f"));
    kv("decoder_busy_s", jnum(t_dec_busy, "%.3f")); kv("decoder_ms_per_latent", jnum(n_dec ? 1e3 * t_dec_busy / n_dec : -1, "%.2f"));
    kv("decoder_calls", std::to_string(n_dec)); kv("decoder_passes", std::to_string(n_pass)); kv("decoder_batch", std::to_string(d.dec_batch));
    kv("decoder_ramp", std::to_string(d.dec_ramp)); kv("decoder_wait", d.dec_wait ? "true" : "false");
    kv("kernel", jstr(kernel_name(d.opt))); kv("decoder_kernel", jstr(tdec_kernel_name(d.dec))); kv("cpu", jstr(d.cpu));
    j += "}";
    R.json = j;
    return R;
}

static void write_f32(const std::string &path, const std::vector<float> &v) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) return;
    fwrite(v.data(), 4, v.size(), f);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s cb0.bin ADAPTER_DIR voice.bin --decoder vv.bin --text-file F [..] "
                        "[--modes natural,fast,fastest] [--warm 1] [--reps 10] [--threads N | --cb0-threads A --ad-threads B] [--dec-threads C] "
                        "[--cache F] [--json F] [--wav-dir D] [--dump-dir D] [--dump-all]  (see the header of turbo_dev.cpp)\n", argv[0]);
        return 1;
    }
    Dev d;
    Options &opt = d.opt;
    cpu_defaults(opt);
    std::vector<std::pair<std::string, std::string>> texts;   // id, text
    std::string decoder, cache, json_path, wav_dir, dump_dir, modes = "natural,fast,fastest";
    std::vector<int> cb0_cpus, ad_cpus, pf_cpus;
    int threads = 0, warm = 1, reps = 10, flow_steps = 0;
    int64_t seed0 = 1000;
    bool first_short = false, dump_all = false;
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--decoder") decoder = val();
        else if (a == "--text-file") {
            const std::string p = val();
            std::string stem = p.substr(p.find_last_of('/') == std::string::npos ? 0 : p.find_last_of('/') + 1);
            if (stem.find('.') != std::string::npos) stem = stem.substr(0, stem.rfind('.'));
            std::string t = read_file(p.c_str());
            while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
            texts.emplace_back(stem, t);
        } else if (a == "--text") texts.emplace_back("text", val());
        else if (a == "--modes") modes = val();
        else if (a == "--first-segment") first_short = val() == "short";
        else if (a == "--language") d.language = val();
        else if (a == "--tag") d.tag = val();
        else if (a == "--warm") warm = atoi(val().c_str());
        else if (a == "--reps") reps = atoi(val().c_str());
        else if (a == "--seed") seed0 = atoll(val().c_str());
        else if (a == "--threads") threads = atoi(val().c_str());
        else if (a == "--cb0-threads") d.cb0_threads = atoi(val().c_str());
        else if (a == "--ad-threads") d.ad_threads = atoi(val().c_str());
        else if (a == "--dec-threads") d.dec_threads = atoi(val().c_str());
        else if (a == "--dec-batch") d.dec_batch = std::max(1, atoi(val().c_str()));
        else if (a == "--dec-ramp") d.dec_ramp = std::max(0, atoi(val().c_str()));
        else if (a == "--dec-wait") d.dec_wait = atoi(val().c_str()) != 0;
        else if (a == "--cb0-cpus") parse_cpus(val(), cb0_cpus);
        else if (a == "--ad-cpus") parse_cpus(val(), ad_cpus);
        else if (a == "--pf-cpus") parse_cpus(val(), pf_cpus);
        else if (a == "--dec-cpus") parse_cpus(val(), d.dec_cpus);
        else if (a == "--cache") cache = val();
        else if (a == "--json") json_path = val();
        else if (a == "--wav-dir") wav_dir = val();
        else if (a == "--dump-dir") dump_dir = val();
        else if (a == "--dump-all") dump_all = true;
        else if (a == "--no-trim") d.lead_ms = -1;
        else if (a == "--lead-ms") d.lead_ms = atoi(val().c_str());
        else if (a == "--no-fade") d.fade = false;
        else if (a == "--headroom-db") d.headroom_db = atof(val().c_str());
        else if (a == "--flow-steps") flow_steps = atoi(val().c_str());
        else if (a == "--kernel") { const std::string k = val(); if (!kernel_option(opt, k)) { fprintf(stderr, "unknown --kernel %s\n", k.c_str()); return 1; } }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (texts.empty()) { fprintf(stderr, "--text-file or --text is required\n"); return 1; }
    if (decoder.empty()) { fprintf(stderr, "--decoder vv.bin (web/vv.bin of TontaubeAI/TontaubeV1.1-Flash) is required\n"); return 1; }
    std::vector<int> mode_list;
    for (size_t p = 0; p < modes.size();) {
        size_t q = modes.find(',', p);
        if (q == std::string::npos) q = modes.size();
        const std::string m = modes.substr(p, q - p);
        p = q + 1;
        int k = m == "natural" ? 0 : m == "fast" ? 1 : m == "fastest" ? 2 : -1;
        if (k < 0) { fprintf(stderr, "unknown mode %s\n", m.c_str()); return 1; }
        mode_list.push_back(k);
    }
    d.two_pools = d.ad_threads > 0 || !ad_cpus.empty();
    if (d.two_pools && d.cb0_threads <= 0) d.cb0_threads = cb0_cpus.empty() ? 1 : (int)cb0_cpus.size();
    if (d.two_pools && d.ad_threads <= 0) d.ad_threads = ad_cpus.empty() ? 1 : (int)ad_cpus.size();
    if (!d.two_pools) d.cb0_threads = threads > 0 ? threads : std::max(1, d.cb0_threads);
    d.cpu = cpu_model();
    auto cs = [](const std::vector<int> &v) { std::string r; for (size_t k = 0; k < v.size(); k++) r += (k ? "," : "") + std::to_string(v[k]); return r.empty() ? std::string("any") : r; };
    d.s_cb0 = cs(cb0_cpus); d.s_ad = cs(ad_cpus); d.s_pf = cs(pf_cpus); d.s_dec = cs(d.dec_cpus);

    cpu_resolve(opt);
    Pool pool, pool_ad, pool_pf;
    Pool *pa = &pool;
    if (d.two_pools) { pool_ad.start(d.ad_threads, ad_cpus); pa = &pool_ad; }
    if (!pf_cpus.empty()) { pool_pf.start((int)pf_cpus.size(), pf_cpus); d.ch.pool_pf = &pool_pf; }   // the CB0 prefill on its own pool
    pool.start(d.cb0_threads, cb0_cpus);
    d.ch.ad.flow_steps = flow_steps;
    const double tl = now_s();
    const std::string le = d.ch.load(argv[1], argv[2], argv[3], &pool, pa, opt, cache, 0);
    if (!le.empty()) { fprintf(stderr, "%s\n", le.c_str()); return 2; }
    // the decoder: created on a thread on the decoder's cpus (its pool pins the creating thread to the first cpu)
    std::string derr;
    std::thread ld([&]() {
        set_affinity(d.dec_cpus);
        d.dec = tdec_create(decoder.c_str(), std::max(1, d.dec_threads), d.dec_cpus, &derr);
    });
    ld.join();
    if (!d.dec) { fprintf(stderr, "%s\n", derr.c_str()); return 2; }
    d.fp_dec = tdec_fingerprint(d.dec);
    d.state_n = tdec_state_size(d.dec);
    {   // first call: sets the decoder up (as the app's load)
        std::vector<float> z(64 * d.dec_batch, 0.f), a(TDEC_HOP * (size_t)d.dec_batch);
        tdec_reset(d.dec);
        tdec_step(d.dec, z.data(), a.data());
        tdec_step_n(d.dec, d.dec_batch, z.data(), a.data());   // sizes the work buffers for the largest group
        tdec_reset(d.dec);
    }
    d.ch.ad.start(d.ch.pc.data(), d.ch.P, d.ch.plat.data(), d.ch.Pl, nullptr);   // the adapter's voice prefix once (cached for every request)
    fprintf(stderr, "[load] %.1f s: CB0 %lld layers, adapter %zu MiB, %s, %s kernels, decoder %s (VVDec, %s kernels, %d threads), cache %s (%s%s%s)\n", now_s() - tl,
            (long long)d.ch.m0.NL, d.ch.ad.weight_bytes() >> 20,
            d.two_pools ? ("CB0 " + std::to_string(d.cb0_threads) + " + adapter " + std::to_string(d.ad_threads) + " threads in parallel").c_str()
                        : (std::to_string(d.cb0_threads) + " threads (CB0 and adapter in turn)").c_str(),
            kernel_name(opt).c_str(), decoder.c_str(), tdec_kernel_name(d.dec), d.dec_threads,
            cache.empty() ? "-" : cache.c_str(), d.ch.vc.has_kv() ? "voice block" : "no voice block",
            d.ch.vc.lead.empty() ? "" : ", lead latents (fast)", d.ch.vc.lead2.empty() ? "" : ", lead latent (fastest)");
    FILE *jf = json_path.empty() ? nullptr : fopen(json_path.c_str(), "a");
    if (!wav_dir.empty()) mkdir(wav_dir.c_str(), 0755);
    if (!dump_dir.empty()) mkdir(dump_dir.c_str(), 0755);
    int bad = 0;
    for (auto &tx : texts) {
        for (int m : mode_list) {
            for (int i = -warm; i < reps; i++) {
                Req q;
                q.id = tx.first; q.text = tx.second; q.mode = m; q.first_short = first_short && m > 0;
                q.warmup = i < 0; q.rep = i < 0 ? i + warm : i;
                q.seed = seed0 + (i < 0 ? -1 : i);
                ReqRes R = run_request(d, q);
                if (!R.err.empty()) { fprintf(stderr, "[%s %s] error: %s\n", tx.first.c_str(), MODE[m], R.err.c_str()); bad++; continue; }
                printf("%s\n", R.json.c_str());
                fflush(stdout);
                if (jf) { fprintf(jf, "%s\n", R.json.c_str()); fflush(jf); }
                if (i == 0 || dump_all) {
                    const std::string stem = tx.first + "_" + MODE[m] + (dump_all ? ".r" + std::to_string(i) : "");
                    if (!wav_dir.empty()) WavOut::write(wav_dir + "/" + stem + ".wav", R.pcm);
                    if (!dump_dir.empty()) {
                        write_f32(dump_dir + "/" + stem + ".lat.f32", R.lat_raw);
                        write_f32(dump_dir + "/" + stem + ".dec.f32", R.dec_raw);
                        write_f32(dump_dir + "/" + stem + ".pcm.f32", R.pcm);
                    }
                }
            }
        }
    }
    if (jf) fclose(jf);
    tdec_destroy(d.dec);
    return bad ? 3 : 0;
}
