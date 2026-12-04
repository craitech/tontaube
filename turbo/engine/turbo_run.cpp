// turbo_run: text + language / tag + voice + seed -> VibeVoice latents, as one program:
// the TontaubeV1.1 CB0 model (int4 release, export_cb0.py) generates the DualCodec CB0 codes; the final-norm hidden
// state of every code token goes straight into the one-token adapter (vvd1), which produces CB1..CB7 picks and latents.
// The engine is chain.h; this file is its command line.
//
//   turbo_run cb0.bin ADAPTER_DIR voice.bin --text "..." [--language english] [--tag audiobook] [--seed N] [--flow-steps N] [--out X]
//            [--threads N] [--cpus a,b,..]                       one pool: CB0 and adapter in turn (as before)
//            [--cb0-cpus a,b --ad-cpus c,d | --cb0-threads N --ad-threads M]   two pools: in parallel
//            [--pf-cpus a,b]                                     the CB0 prefill on these cpus (first = CB0's first)
//            [--place-cache F] [--place-new] [--place-only]     without any of the switches above: the placement by
//                                                                self-measurement (placement.h), cached in F
//                                                                (default ~/.cache/tt_engine/placement.txt), on the
//                                                                cpus of the process's affinity / TT_CPUS
//            [--cache FILE] [--vkv 0|1] [--start natural|fast|fastest] [--lead-cache 0|1] [--lead-zero] [--check-vkv]
//            [--max-new N] [--kernel scalar|neon|mm|avx2|avxvnni|avx512] [--act 16|8] [--adapter-voice F]
//            [--force codes.bin] [--dump] [--prompt-only]
//            [--first-segment full|short]                        short: the first text piece cut short (start mode fast only)
//            [--fake-codes N]                                    --prompt-only: N made-up codes as each previous segment
//            [--split-test FILE]                                 the text splitter only (gate_split.py): no models are run
//
// cb0.bin: export_cb0.py (the engine's Model + embedding rows + the front end's table). ADAPTER_DIR: vvd1's
// export_vvd1.py output ("-": the CB0 model alone). voice.bin (make_voice.py): prompt_codes int32 [P, 2] (CB0, CB1),
// prompt_lat float32 [Pl, 64] (raw VibeVoice latents); the CB0 codes are also the CB0 model's voice prompt.
// --cache: the voice's cache file (chain.h VoiceCache: the CB0 voice block, the lead latents), read when it exists and
// written when something new was computed; it turns --vkv on (the voice block from the cache) unless --vkv 0.
// --vkv 1 without --cache computes the block in memory first. --start fast: the prompt ends in the lead codes; with
// the cache's lead latents (--lead-cache 1) their frames run no flow head; the first fast run records them.
// --check-vkv: the voice block restored at its own positions must equal the block computed there (bit for bit).
// What runs and how: chain.h. Differences from the server (not bit-comparable): the sampler's random numbers
// (std::mt19937_64 exponential race, not torch's CUDA generator), the adapter's fresh flow noise (vvd1's counter hash;
// the start noise is the server's frame_noise).
#include "chain.h"

static void parse_cpus(const std::string &v, std::vector<int> &out) {
    size_t p = 0;
    while (p < v.size()) { out.push_back(atoi(v.c_str() + p)); p = v.find(',', p); if (p == std::string::npos) break; p++; }
}

// --split-test: for every line of FILE (a text; "\\n" is a newline, "\\\\" a backslash) the cleaned text and the pieces the
// streaming route would make of it (sanitize, split, merge, short first segment), one escaped line each:
//   T<TAB>cleaned text, then P<TAB>piece per piece, then L<TAB>first window's lookahead. Only the front end's table is read.
static std::string esc(const std::string &s) {
    std::string o;
    for (char c : s) { if (c == '\n') o += "\\n"; else if (c == '\\') o += "\\\\"; else o += c; }
    return o;
}
static int run_split_test(const char *cb0, const std::string &path, bool short_first) {
    File f0;
    if (!f0.open(cb0) || !f0.has("frontend")) { fprintf(stderr, "cannot read the front-end table of %s\n", cb0); return 2; }
    FrontEnd fe;
    { const Tensor &t = f0.get("frontend"); fe.parse((const char *)t.p, t.nbytes); }
    const std::string all = read_file(path.c_str());
    size_t a = 0;
    while (a < all.size()) {
        size_t b = all.find('\n', a);
        if (b == std::string::npos) b = all.size();
        std::string line = all.substr(a, b - a), text;
        a = b + 1;
        for (size_t i = 0; i < line.size(); i++) {
            if (line[i] == '\\' && i + 1 < line.size()) { text += line[i + 1] == 'n' ? '\n' : line[i + 1]; i++; }
            else text += line[i];
        }
        const std::vector<uint32_t> seg = fe.sanitize(utf8_decode(text));
        printf("T\t%s\n", esc(utf8_encode(seg)).c_str());
        tsplit::SplitCfg cfg;
        cfg.max_chars = fe.C("max_chars");
        cfg.short_first = short_first;
        tsplit::Plan pl = tsplit::plan_text(tsplit::U(seg.begin(), seg.end()), cfg);
        for (const tsplit::U &p : pl.pieces) printf("P\t%s\n", esc(utf8_encode(std::vector<uint32_t>(p.begin(), p.end()))).c_str());
        printf("L\t%lld\n", (long long)pl.look0);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s cb0.bin ADAPTER_DIR voice.bin --text \"...\" [--language L] [--tag T] [--seed N] [--out X]\n"
                        "       [--threads N] [--cpus a,b] [--cb0-cpus a,b --ad-cpus c,d] [--cb0-threads N --ad-threads M] [--pf-cpus a,b]\n"
                        "       (none of these: placement by self-measurement; [--place-cache F] [--place-new] [--place-only])\n"
                        "       [--cache F] [--vkv 0|1] [--start natural|fast|fastest] [--lead-cache 0|1] [--lead-zero] [--check-vkv]\n"
                        "       [--max-new N] [--kernel K] [--act B] [--adapter-voice F] [--force codes.bin] [--dump] [--prompt-only]\n",
                argv[0]);
        return 1;
    }
    Options opt;
    cpu_defaults(opt);
    int threads = 1, cb0_threads = 0, ad_threads = 0;
    std::vector<int> cpus, cb0_cpus, ad_cpus, pf_cpus;
    std::string text, language = "english", tag = "audiobook", out_path, force_path, adapter_voice, cache, split_test;
    int flow_steps = 0;
    int64_t seed = 0, max_new = -1, fake_codes = 20;
    int vkv = -1;
    bool prompt_only = false, have_text = false, check_vkv = false;
    bool place_explicit = false, place_new = false, place_only = false;
    std::string place_cache = PlaceCache::default_path();
    ChainOpts co;
    co.parallel = false;
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--text") { text = val(); have_text = true; }
        else if (a == "--text-file") { text = read_file(val().c_str()); have_text = true; }
        else if (a == "--language") language = val();
        else if (a == "--tag") tag = val();
        else if (a == "--seed") seed = atoll(val().c_str());
        else if (a == "--out") out_path = val();
        else if (a == "--threads") { threads = atoi(val().c_str()); place_explicit = true; }
        else if (a == "--cpus") { parse_cpus(val(), cpus); place_explicit = true; }
        else if (a == "--cb0-cpus") { parse_cpus(val(), cb0_cpus); place_explicit = true; }
        else if (a == "--ad-cpus") { parse_cpus(val(), ad_cpus); place_explicit = true; }
        else if (a == "--pf-cpus") { parse_cpus(val(), pf_cpus); place_explicit = true; }
        else if (a == "--cb0-threads") { cb0_threads = atoi(val().c_str()); place_explicit = true; }
        else if (a == "--ad-threads") { ad_threads = atoi(val().c_str()); place_explicit = true; }
        else if (a == "--place-cache") place_cache = val();
        else if (a == "--place-new") place_new = true;
        else if (a == "--place-only") place_only = true;
        else if (a == "--cache") cache = val();
        else if (a == "--vkv") vkv = atoi(val().c_str());
        else if (a == "--start") { const std::string m = val(); if (m != "natural" && m != "fast" && m != "fastest") { fprintf(stderr, "--start natural|fast|fastest\n"); return 1; } co.fast = m != "natural"; co.fastest = m == "fastest"; }
        else if (a == "--lead-cache") co.lead_cache = atoi(val().c_str()) != 0;
        else if (a == "--lead-zero") co.lead_zero = true;
        else if (a == "--check-vkv") check_vkv = true;
        else if (a == "--max-new") max_new = atoll(val().c_str());
        else if (a == "--kernel") { const std::string k = val(); if (!kernel_option(opt, k)) { fprintf(stderr, "unknown --kernel %s (scalar neon mm avx2 avxvnni avx512)\n", k.c_str()); return 1; } }
        else if (a == "--act") opt.act_bits = atoi(val().c_str());
        else if (a == "--usdot") opt.usdot = atoi(val().c_str()) != 0;
        else if (a == "--v8") opt.v8 = atoi(val().c_str()) != 0;
        else if (a == "--fml") opt.fml = atoi(val().c_str()) != 0;
        else if (a == "--adapter-voice") adapter_voice = val();
        else if (a == "--flow-steps") flow_steps = atoi(val().c_str());
        else if (a == "--force") force_path = val();
        else if (a == "--dump") co.dump = true;
        else if (a == "--first-segment") { const std::string m = val(); if (m != "full" && m != "short") { fprintf(stderr, "--first-segment full|short\n"); return 1; } co.first_short = m == "short"; }
        else if (a == "--split-test") split_test = val();
        else if (a == "--fake-codes") fake_codes = atoll(val().c_str());
        else if (a == "--prompt-only") prompt_only = true;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    if (!split_test.empty()) return run_split_test(argv[1], split_test, co.first_short);
    if (!have_text) { fprintf(stderr, "--text is required\n"); return 1; }
    co.vkv = vkv < 0 ? !cache.empty() : vkv != 0;
    bool two_pools = !ad_cpus.empty() || ad_threads > 0;
    const bool place_auto = !place_explicit && !prompt_only && !check_vkv;
    if (two_pools) {
        if (cb0_threads <= 0) cb0_threads = cb0_cpus.empty() ? 1 : (int)cb0_cpus.size();
        if (ad_threads <= 0) ad_threads = ad_cpus.empty() ? 1 : (int)ad_cpus.size();
    }
    const double t_start = now_s();

    // ---- forced codes (the gate): codes[0] must be the silence code
    if (!force_path.empty()) {
        File ff;
        if (!ff.open(force_path.c_str())) { fprintf(stderr, "cannot read %s\n", force_path.c_str()); return 2; }
        const Tensor &t = ff.get("codes");
        co.forced.assign((const int32_t *)t.p, (const int32_t *)t.p + t.dims[0]);
        if (co.forced.empty()) { fprintf(stderr, "no forced codes in %s\n", force_path.c_str()); return 2; }
    }

    // ---- engine: one pool for the CB0 model and the adapter, or one each
    cpu_resolve(opt);
    const double tl = now_s();
    Pool pool, pool_ad, pool_pf;
    Pool *pc = &pool, *pa = &pool;
    if (!place_auto) {
        if (two_pools) {
            pool_ad.start(ad_threads, ad_cpus);  // pins this thread to ad_cpus[0]; the run's threads pin themselves
            pa = &pool_ad;
        }
        if (!pf_cpus.empty()) pool_pf.start((int)pf_cpus.size(), pf_cpus);
        if (two_pools) pool.start(cb0_threads, cb0_cpus);
        else pool.start(threads, cpus);
    }
    Chain ch;
    if (!pf_cpus.empty()) ch.pool_pf = &pool_pf;
    if (!adapter_voice.empty()) ch.ad.voice_in = adapter_voice;
    ch.ad.flow_steps = flow_steps;     // 0: the export's 24; another count needs <adapter dir>/flow_tm.bin (vvd1/export_flow_tm.py)
    const std::string e = ch.load(argv[1], argv[2], argv[3], pc, pa, opt, cache,
                                  std::max<int64_t>(max_new, (int64_t)co.forced.size()));
    if (!e.empty()) { fprintf(stderr, "%s\n", e.c_str()); return 2; }
    if (place_auto) {  // the models are loaded and packed: measure (or read the cache), choose, start the pools
        PlaceBench bench;
        ch.bench_items(bench);
        PlaceNeeds nd;
        nd.adapter = ch.use_adapter;
        nd.parallel = co.forced.empty();  // forced codes run in turn
        const double tp = now_s();
        int nm = 0;
        const PlaceChoice pch = auto_place(bench, nd, place_cache, (uint64_t)kernel_id(opt), place_new, cpu_topo(), &nm);
        fprintf(stderr, "[place] %s\n[place] %s\n[place] CB0 on %s, adapter on %s%s, prefill on %s; %d candidates measured in %.1f s (cache %s)\n",
                cpu_topo().describe().c_str(), pch.why.c_str(), cpus_str(pch.cb0).c_str(), cpus_str(pch.ad).c_str(),
                pch.parallel ? " (parallel)" : " (in turn)", cpus_str(pch.pf.empty() ? pch.cb0 : pch.pf).c_str(), nm,
                now_s() - tp, place_cache.empty() ? "-" : place_cache.c_str());
        if (place_only) return 0;
        two_pools = pch.parallel;
        cb0_cpus = pch.cb0;
        ad_cpus = pch.ad;
        cb0_threads = (int)pch.cb0.size();
        ad_threads = (int)pch.ad.size();
        threads = cb0_threads;
        if (two_pools) { pool_ad.start(ad_threads, ad_cpus); pa = &pool_ad; }
        if (!pch.pf.empty()) { pool_pf.start((int)pch.pf.size(), pch.pf); ch.pool_pf = &pool_pf; }
        pool.start(cb0_threads, cb0_cpus);
        ch.set_pools(&pool, pa);
        cpus = cb0_cpus;
    }
    if (max_new > 0) ch.max_tok = max_new;
    if (!co.forced.empty() && co.forced[0] != (int)ch.fe.S("silence_code")) {
        fprintf(stderr, "forced codes must start with the silence code %d\n", (int)ch.fe.S("silence_code"));
        return 2;
    }
    std::string pl;
    if (two_pools) {
        auto cl = [](const std::vector<int> &c) { std::string s; for (int x : c) s += (s.empty() ? "" : ",") + std::to_string(x); return s.empty() ? std::string("-") : s; };
        pl = "CB0 " + std::to_string(cb0_threads) + " threads on cpus " + cl(cb0_cpus) + ", adapter " + std::to_string(ad_threads) +
             " threads on cpus " + cl(ad_cpus);
    } else pl = std::to_string(threads) + " threads (CB0 and adapter in turn" + (cpus.empty() ? "" : " on cpus " + cpus_str(cpus)) + ")";
    if (ch.pool_pf) pl += ", prefill on cpus " + cpus_str(ch.pool_pf->cpus);
    if (place_auto) pl += " [placement by measurement]";
    fprintf(stderr, "[load] %.1f s: CB0 %lld layers, adapter weights %zu MiB, %s, %s kernels, act int%d, cache %s (%s%s)\n",
            now_s() - tl, (long long)ch.m0.NL, ch.use_adapter ? ch.ad.weight_bytes() >> 20 : 0, pl.c_str(),
            kernel_name(opt).c_str(), opt.act_bits, cache.empty() ? "-" : cache.c_str(),
            ch.vc.has_kv() ? "voice block" : "no voice block", ch.vc.lead.empty() ? "" : ", lead latents");
    co.parallel = two_pools;

    if (check_vkv) {  // the restore against the computation at the same positions, every byte of the cache rows
        const double tk = now_s();
        ch.make_vkv();
        const Model &m = ch.m0;
        auto rows = [&]() {
            std::vector<uint8_t> b;
            for (int64_t l = 0; l < m.NL; l++)
                for (int64_t h = 0; h < m.nkv; h++) {
                    for (int kvs = 0; kvs < 2; kvs++) {
                        const uint8_t *p = (const uint8_t *)(m.kv + (((l * 2 + kvs) * m.nkv + h) * m.S) * HD);
                        b.insert(b.end(), p, p + (size_t)ch.Pv * HD * sizeof(kv_t));
                    }
                    for (int64_t j = 0; j < ch.Pv; j++) {
                        for (int d = 0; d < HD; d++) b.push_back((uint8_t)m.v8[(size_t)(l * m.nkv + h) * m.S * HD + v8_index(m.S, d, j)]);
                        const float s = m.v8s[(l * m.nkv + h) * m.S + j];
                        b.insert(b.end(), (const uint8_t *)&s, (const uint8_t *)&s + 4);
                    }
                }
            return b;
        };
        const std::vector<uint8_t> direct = rows();
        std::vector<float> pos(ch.Pv);
        for (int64_t i = 0; i < ch.Pv; i++) pos[i] = ch.rope_pos(i + 1);
        ch.put_vkv(pos.data());
        const std::vector<uint8_t> restored = rows();
        size_t nd = 0;
        for (size_t i = 0; i < direct.size(); i++) nd += direct[i] != restored[i];
        printf("CHECK-VKV voice block of %lld tokens, %zu bytes of cache rows: %s (%zu bytes differ), %.2f s\n", (long long)ch.Pv,
               direct.size(), nd == 0 ? "restore == computation" : "DIFFERENT", nd, now_s() - tk);
        return nd == 0 ? 0 : 5;
    }

    // ---- the prompt only (gate_prompt.py)
    if (prompt_only) {
        std::string lang = language, tg = tag;
        std::vector<uint32_t> seg;
        const std::vector<int32_t> *hdr = nullptr;
        const std::string ce = ch.check(text, lang, tg, seg, &hdr, co.fastest);
        if (!ce.empty()) { fprintf(stderr, "%s\n", ce.c_str()); return 1; }
        const tsplit::Plan pl = ch.plan(seg, co.fast, co.first_short);
        printf("TEXT %s\n", utf8_encode(seg).c_str());
        printf("SEGMENTS %zu lookahead0 %lld\n", pl.pieces.size(), (long long)pl.look0);
        // every segment's prompt; the previous segment's codes are made up (code i of segment k: (i * 104729 + k * 7919) mod
        // 16384, --fake-codes of them) so that gate_segments.py can compare the server's prompts without running a model
        OutFile of;
        std::vector<int32_t> prev;
        for (size_t k = 0; k < pl.pieces.size(); k++) {
            std::vector<int32_t> ids;
            std::vector<int64_t> lpos;
            std::vector<float> pos;
            int64_t nc = 0;
            ch.prompt_seg(pl, k, k == 0 ? pl.look0 : 50, *hdr, co.fast, prev, ids, lpos, pos, nc, co.fastest);
            printf("PROMPT segment %zu tokens=%zu voice=%lld header=%zu language=%s tag=%s start=%s previous codes %zu\n", k, ids.size(),
                   (long long)ch.Pv, hdr->size(), lang.c_str(), tg.c_str(), co.fastest ? "fastest" : co.fast ? "fast" : "natural", prev.size());
            const std::vector<int32_t> lp(lpos.begin(), lpos.end());
            of.i32("ids." + std::to_string(k), ids.data(), {(uint64_t)ids.size()});
            of.i32("pos." + std::to_string(k), lp.data(), {(uint64_t)lp.size()});
            prev.clear();
            for (int64_t i = 0; i < fake_codes; i++) prev.push_back((int32_t)((i * 104729 + (int64_t)k * 7919) % 16384));
        }
        if (!out_path.empty() && !of.save(out_path.c_str())) { fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 2; }
        return 0;
    }

    ChainRun r;
    int64_t n_cached = 0;
    const double t_run0 = now_s();
    const std::string re = ch.run(text, language, tag, seed, co, []() { return false; },
                                  [&](int64_t, const float *, const float *, bool cached) { n_cached += cached; }, r);
    if (!re.empty()) { fprintf(stderr, "%s\n", re.c_str()); return 3; }
    printf("TEXT %s\n", r.text.c_str());
    printf("PROMPT tokens=%lld voice=%lld prefilled=%lld (voice block %s) start=%s%s\n", (long long)r.prompt_tokens,
           (long long)ch.Pv, (long long)r.prefilled, co.vkv ? "from the cache" : "computed", co.fastest ? "fastest" : co.fast ? "fast" : "natural",
           co.fast ? (r.lead_given ? " (lead latents from the cache)" : r.lead_recorded ? " (lead latents computed, recorded)" : " (lead latents computed)") : "");
    const int64_t K = r.codes, T = (int64_t)r.lat.size() / Chain::LD;
    const double audio_s = T * 3200.0 / 24000.0, wall = r.wall, total = now_s() - t_start;
    const double adapter_all = r.t_adapter + r.t_prefix;
    printf("RUN codes=%lld (%s) latents=%lld audio_s=%.2f wall_s=%.2f rtf=%.3f first_latent_s=%.2f (from the utterance's start; "
           "%.2f with load) first_state_s=%.2f %s\n",
           (long long)K, r.end_reason.c_str(), (long long)T, audio_s, wall, wall / std::max(1e-9, audio_s), r.t_first_lat,
           r.t_first_lat + (t_run0 - t_start), r.t_first_state, r.parallel ? "parallel" : "in turn");
    if (r.segments > 1 || co.first_short) {
        printf("SEGMENTS %lld (first window lookahead %lld):", (long long)r.segments, (long long)r.look0);
        for (int64_t k = 0; k < r.segments; k++)
            printf(" [%zu chars, %lld codes, %s]", utf8_decode(r.seg_text[(size_t)k]).size(), (long long)r.seg_codes[(size_t)k], r.seg_end[(size_t)k].c_str());
        printf("\nRESTARTS %lld at code frames", (long long)r.restarts);
        for (int64_t f : r.restart_at) printf(" %lld", (long long)f);
        printf(" (latent offsets");
        for (int64_t f : r.restart_at) printf(" %lld", (long long)(3 * f / 5));
        printf(")\n");
    }
    printf("TIME prefill %.2f s (%lld of %lld tokens, %.1f tok/s%s) | cb0 steps %.2f s (%lld, %.2f tok/s, %.1f ms/tok; sampling %.3f s) | "
           "adapter %.2f s (prefix %.2f s, %lld frames %.2f s, %.2f frames/s; waited %.2f s) | total %.2f s with load\n",
           r.t_prefill, (long long)r.prefilled, (long long)r.prompt_tokens, r.prefilled / std::max(1e-9, r.t_prefill - r.t_vkv),
           r.t_vkv > 0 ? (", voice block computed in " + std::to_string(r.t_vkv).substr(0, 5) + " s").c_str() : "",
           r.t_cb0, (long long)r.steps, r.steps / std::max(1e-9, r.t_cb0), 1e3 * r.t_cb0 / std::max<int64_t>(1, r.steps), r.t_sample,
           adapter_all, r.t_prefix, (long long)r.frames, r.t_adapter, r.frames / std::max(1e-9, r.t_adapter), r.t_ad_wait, total);
    printf("SHARE prefill %.1f%% cb0 %.1f%% adapter %.1f%% (prefix %.1f%%) other %.1f%%%s\n", 100 * r.t_prefill / wall,
           100 * r.t_cb0 / wall, 100 * adapter_all / wall, 100 * r.t_prefix / wall,
           100 * (wall - r.t_prefill - r.t_cb0 - adapter_all) / wall, r.parallel ? " (parallel: shares overlap)" : "");
    printf("CODES");
    for (int64_t j = 0; j < K; j++) printf(" %d", r.code_list[j]);
    printf("\n");
    fflush(stdout);
    if (!out_path.empty()) {
        const int64_t LD = Chain::LD, H = ch.m0.H, n_local = ch.fe.C("n_local");
        OutFile of;
        of.i32("codes", r.code_list.data(), {(uint64_t)K});
        of.i32("present", r.present.data(), {(uint64_t)K});
        of.f32("lat_raw", r.lat_raw.data(), {(uint64_t)T, (uint64_t)LD});
        of.f32("lat", r.lat.data(), {(uint64_t)T, (uint64_t)LD});
        const uint64_t Jm = r.picks.size() / 7;
        std::vector<int32_t> pt(r.picks.size());
        for (uint64_t m = 0; m < Jm; m++)
            for (int k = 0; k < 7; k++) pt[(size_t)k * Jm + m] = r.picks[m * 7 + k];
        of.i32("picks", pt.data(), {7, Jm});
        of.i32("ids", r.ids.data(), {(uint64_t)r.ids.size()});
        of.i32("pos", r.lpos.data(), {(uint64_t)r.lpos.size()});
        {  // the segments: the codes of each, the codes before it, the restart frames, every segment's prompt
            auto v32 = [](const std::vector<int64_t> &x) { return std::vector<int32_t>(x.begin(), x.end()); };
            const std::vector<int32_t> sc = v32(r.seg_codes), sb = v32(r.seg_b), ra = v32(r.restart_at);
            of.i32("seg_codes", sc.data(), {(uint64_t)sc.size()});
            of.i32("seg_b", sb.data(), {(uint64_t)sb.size()});
            of.i32("restart_at", ra.data(), {(uint64_t)ra.size()});
            for (size_t k = 0; k < r.seg_ids.size(); k++) {
                const std::vector<int32_t> &lp = r.seg_lpos[k];
                of.i32("ids." + std::to_string(k), r.seg_ids[k].data(), {(uint64_t)r.seg_ids[k].size()});
                of.i32("pos." + std::to_string(k), lp.data(), {(uint64_t)lp.size()});
            }
        }
        if (co.dump) {
            of.f32("states", r.states.data(), {(uint64_t)(r.states.size() / H), (uint64_t)H});
            of.f32("logits", r.logits.data(), {(uint64_t)(r.logits.size() / n_local), (uint64_t)n_local});
        }
        const double timing[8] = {r.t_prefill, r.t_cb0, adapter_all, r.t_prefix, wall, (double)r.prompt_tokens, (double)r.steps, audio_s};
        std::vector<float> tf(timing, timing + 8);
        of.f32("timing", tf.data(), {8});
        const double timing2[8] = {r.t_first_lat, r.t_first_state, (double)r.prefilled, r.t_vkv, r.t_ad_wait, r.t_adapter,
                                   (double)r.frames, r.parallel ? 1.0 : 0.0};
        std::vector<float> tf2(timing2, timing2 + 8);
        of.f32("timing2", tf2.data(), {8});
        if (!of.save(out_path.c_str())) { fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 2; }
    }
    return 0;
}
