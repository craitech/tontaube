// Threads and cores for the CB0 model, the adapter and the decoder, chosen by a short self-measurement instead of the
// constants of one device. Included by tt_engine.cpp (needs Pool, Model, Lin, CpuTopo); the choice itself
// (choose_placement) is a pure function of the measurements, unit-tested with synthetic tables (placement_test.cpp).
//
// Measured, each candidate a few hundred ms (PlaceBench), cached in a small text file with a fingerprint of the
// hardware, the kernels and the models (PlaceCache):
//   solo(kind, t, smt)  one CB0 pass (the linear layers of a decode step: every k-th layer, scaled, + the audio head)
//                       and one adapter pass (the linears of one frame; the flow head's per-step layers repeated as
//                       in a frame, x 3/5 for the frames that read a latent) on a pool of the first t cores of that
//                       kind (+ their SMT siblings) -> seconds per code and per frame.
//   duo(cpus0, cpus1)   both passes at once, CB0 on cpus0 and the adapter on cpus1: they share the memory bus.
// Chosen (choose_placement):
//   1. usable kinds: one core of every kind runs the CB0 pass; kinds slower than 0.45 x the fastest are left alone
//      (little cores: slow for this, and they carry the UI).
//   2. decoder (when asked for): two cores of the slowest usable kind when there are two usable kinds or more, else
//      1 (4-7 cores) or 2 (8+) cores at the end of the one kind; fewer than 4 cores: it shares the adapter's cores.
//   3. CB0 + adapter on the remaining cores, the candidate with the least time per code:
//        in turn on one pool (t = 1, 2, 3, 4, 6, 8, 12, ... cores of one kind; with SMT siblings when the kind has
//        them): solo(cb0) + solo(adapter);
//        in parallel on two pools (each on one kind, disjoint cores): the three best by max(solo cb0, solo adapter),
//        if that bound beats the best in-turn time by 3 %, measured together: max(duo cb0, duo adapter).
//      Within 3 % of the best the one with fewer hardware threads wins (then in turn before parallel).
//   4. prefill: CB0's cores + the adapter's (same kind; the adapter waits during the prefill) + the free cores of that
//      kind; the decode pools never mix kinds.
// Overridden by the programs' explicit switches (--threads / --cpus / --cb0-cpus / --ad-cpus / --pf-cpus ...).
// The cpus considered (cpu_topo): the process's affinity at start (taskset, cpuset, container), narrowed by the
// environment variable TT_CPUS ("0,1" or "0-3,6") on a machine shared with other jobs.
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

struct PassTimes { double cb0 = 0, ad = 0; };
struct PlaceNeeds {
    bool adapter = true;   // the adapter runs (else CB0 alone)
    bool decoder = false;  // reserve cores for the decoder (the app)
    bool parallel = true;  // CB0 and adapter may run on two pools at once
};
struct PlaceChoice {
    std::vector<int> cb0, ad, pf, dec;  // cpus; in turn: ad == cb0; pf empty: the prefill on CB0's pool
    bool parallel = false;
    double t_code = 0;                   // seconds per code (CB0 step + adapter frame) of the chosen candidate
    std::string why;                     // one line: the candidates and the choice
};
// solo(kind, t, smt): pass times on the first t (free) cores of the kind (+ their SMT siblings)
using SoloFn = std::function<PassTimes(int kind, int t, bool smt)>;
// duo(cpus0, cpus1): CB0 pass on cpus0 and adapter pass on cpus1 at the same time
using DuoFn = std::function<PassTimes(const std::vector<int> &, const std::vector<int> &)>;

static std::string cpus_str(const std::vector<int> &c) {
    std::string s;
    for (size_t i = 0; i < c.size(); i++) s += (i ? "," : "") + std::to_string(c[i]);
    return s.empty() ? "-" : s;
}

// the SMT siblings of these cores (other hardware threads of the same physical cores)
static std::vector<int> smt_siblings(const CpuTopo &topo, const std::vector<int> &cores) {
    std::vector<int> out;
    for (int c : cores) {
        const CpuTopo::Cpu *x = topo.find(c);
        if (!x) continue;
        for (auto &y : topo.cpus)
            if (y.core == x->core && y.id != c) out.push_back(y.id);
    }
    return out;
}

// thread counts tried for a pool of up to n cores
static std::vector<int> place_tsteps(int n) {
    std::vector<int> t;
    for (int v : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128})
        if (v <= n) t.push_back(v);
    if (n > 0 && (t.empty() || t.back() != n)) t.push_back(n);
    return t;
}

static PlaceChoice choose_placement(const CpuTopo &topo, const PlaceNeeds &needs, const SoloFn &solo, const DuoFn &duo) {
    PlaceChoice pc;
    const int nk = (int)topo.kinds.size();
    if (nk == 0) { pc.why = "no cpus"; return pc; }
    char b[256];
    std::string why;
    // 1. one core of every kind
    std::vector<double> t1(nk);
    double best1 = 1e30;
    for (int k = 0; k < nk; k++) {
        t1[k] = topo.kinds[k].cores.empty() ? 1e30 : solo(k, 1, false).cb0;
        best1 = std::min(best1, t1[k]);
    }
    std::vector<int> usable;
    for (int k = 0; k < nk; k++)
        if (!topo.kinds[k].cores.empty() && best1 / t1[k] >= 0.45) usable.push_back(k);
    std::stable_sort(usable.begin(), usable.end(), [&](int a, int c) { return t1[a] < t1[c]; });
    why += "1-core CB0 pass ms:";
    for (int k = 0; k < nk; k++) {
        snprintf(b, sizeof b, " [%s] %.1f%s", cpus_str(topo.kinds[k].cores).c_str(), 1e3 * t1[k],
                 std::find(usable.begin(), usable.end(), k) == usable.end() ? " (not used)" : "");
        why += b;
    }
    // 2. free cores per usable kind; the decoder's
    std::map<int, std::vector<int>> F;
    for (int k : usable) F[k] = topo.kinds[k].cores;
    if (needs.decoder) {
        const int dk = usable.back();
        std::vector<int> &f = F[dk];
        const int n = (int)f.size();
        const int nd = usable.size() >= 2 ? std::min(2, n) : n >= 8 ? 2 : n >= 4 ? 1 : 0;
        // a kind given wholly to the decoder must leave CB0 another kind
        if (nd > 0 && (nd < n || usable.size() >= 2)) {
            pc.dec.assign(f.end() - nd, f.end());
            f.resize(n - nd);
        }
    }
    // 3. candidates
    struct Cand { int k0 = -1, t0 = 0, ka = -1, ta = 0; bool smt = false, par = false; double t = 1e30, lb = 0; };
    std::vector<Cand> turn, par;
    auto part = [&](const PassTimes &p) { return p.cb0 + (needs.adapter ? p.ad : 0.0); };
    for (int k : usable) {
        const int n = (int)F[k].size();
        for (int t : place_tsteps(n)) {
            Cand c;
            c.k0 = c.ka = k; c.t0 = c.ta = t;
            c.t = part(solo(k, t, false));
            turn.push_back(c);
            const std::vector<int> first(F[k].begin(), F[k].begin() + t);
            if (!smt_siblings(topo, first).empty()) {
                Cand s = c;
                s.smt = true;
                s.t = part(solo(k, t, true));
                turn.push_back(s);
            }
        }
    }
    double best_turn = 1e30;
    for (auto &c : turn) best_turn = std::min(best_turn, c.t);
    if (needs.adapter && needs.parallel) {
        for (int k0 : usable)
            for (int t0 : place_tsteps((int)F[k0].size()))
                for (int ka : usable) {
                    const int na = (int)F[ka].size() - (ka == k0 ? t0 : 0);
                    for (int ta : place_tsteps(na)) {
                        Cand c;
                        c.k0 = k0; c.t0 = t0; c.ka = ka; c.ta = ta; c.par = true;
                        c.lb = std::max(solo(k0, t0, false).cb0, solo(ka, ta, false).ad);
                        if (c.lb < 0.97 * best_turn) par.push_back(c);
                    }
                }
        std::stable_sort(par.begin(), par.end(), [](const Cand &a, const Cand &c) { return a.lb < c.lb; });
        if (par.size() > 3) par.resize(3);
        for (auto &c : par) {
            const std::vector<int> c0(F[c.k0].begin(), F[c.k0].begin() + c.t0);
            const int off = c.ka == c.k0 ? c.t0 : 0;
            const std::vector<int> ca(F[c.ka].begin() + off, F[c.ka].begin() + off + c.ta);
            const PassTimes d = duo(c0, ca);
            c.t = std::max(d.cb0, d.ad);
        }
    }
    // 4. the choice: least time; within 3 % fewer hardware threads, then in turn, then the order above
    std::vector<Cand> all = turn;
    all.insert(all.end(), par.begin(), par.end());
    if (all.empty()) { pc.why = why + " | no usable cores"; return pc; }
    double tmin = 1e30;
    for (auto &c : all) tmin = std::min(tmin, c.t);
    auto hw = [](const Cand &c) { return (c.t0 + (c.par ? c.ta : 0)) * (c.smt ? 2 : 1); };
    const Cand *pick = nullptr;
    for (auto &c : all) {
        if (c.t > 1.03 * tmin) continue;
        if (!pick || hw(c) < hw(*pick) || (hw(c) == hw(*pick) && !c.par && pick->par)) pick = &c;
    }
    const Cand &c = *pick;
    std::vector<int> &f0 = F[c.k0];
    pc.parallel = c.par;
    pc.t_code = c.t;
    pc.cb0.assign(f0.begin(), f0.begin() + c.t0);
    if (c.par) {
        const int off = c.ka == c.k0 ? c.t0 : 0;
        pc.ad.assign(F[c.ka].begin() + off, F[c.ka].begin() + off + c.ta);
    } else {
        if (c.smt) { const std::vector<int> s = smt_siblings(topo, pc.cb0); pc.cb0.insert(pc.cb0.end(), s.begin(), s.end()); }
        pc.ad = pc.cb0;
    }
    // prefill: CB0's cores, the adapter's when of the same kind, then the free cores of that kind (+ SMT if chosen)
    std::vector<int> pf = pc.cb0;
    auto add = [&](int x) { if (std::find(pf.begin(), pf.end(), x) == pf.end()) pf.push_back(x); };
    if (c.par && c.ka == c.k0) for (int x : pc.ad) add(x);
    for (int x : f0) add(x);
    if (c.smt) for (int x : smt_siblings(topo, f0)) add(x);
    if (pf.size() > pc.cb0.size()) pc.pf = pf;
    if (needs.decoder && pc.dec.empty()) pc.dec = pc.ad;
    why += " | ms per code: in turn";
    for (auto &x : all) {
        const std::vector<int> c0(F[x.k0].begin(), F[x.k0].begin() + x.t0);
        if (x.par) {
            const int off = x.ka == x.k0 ? x.t0 : 0;
            const std::vector<int> ca(F[x.ka].begin() + off, F[x.ka].begin() + off + x.ta);
            snprintf(b, sizeof b, "%s [%s|%s] %.1f", &x == &all[turn.size()] ? " | parallel (CB0|adapter)" : "",
                     cpus_str(c0).c_str(), cpus_str(ca).c_str(), 1e3 * x.t);
        } else {
            snprintf(b, sizeof b, " [%s%s] %.1f", cpus_str(c0).c_str(), x.smt ? " +smt" : "", 1e3 * x.t);
        }
        why += b;
    }
    snprintf(b, sizeof b, " | chosen: %s, %.1f ms per code", c.par ? "parallel" : "in turn", 1e3 * c.t);
    pc.why = why + b;
    return pc;
}

// ---------------------------------------------------------------- the measurement
// One item of a pass: the layers seq run reps times in a row (M = 1) on model m (its buffers; its pool swapped for the
// candidate's); the time counts scale times (subsampled layers, frames that run a part only sometimes).
struct BenchItem { Model *m = nullptr; std::vector<const Lin *> seq; int reps = 1; double scale = 1.0; };

// CB0-like stack: every step-th layer (scale step), the head's two linears once
static void bench_items_model(Model &m, std::vector<BenchItem> &out, int max_layers, double scale = 1.0, bool head = true) {
    const int64_t NL = (int64_t)m.layers.size();
    const int64_t step = std::max<int64_t>(1, (NL + max_layers - 1) / max_layers);
    int64_t picked = 0;
    for (int64_t l = 0; l < NL; l += step) picked++;
    const double s = scale * (double)NL / (double)std::max<int64_t>(1, picked);
    for (int64_t l = 0; l < NL; l += step) {
        Model::Layer &L = m.layers[l];
        for (const Lin *x : {&L.qkv, &L.o, &L.gate_up, &L.down}) out.push_back({&m, {x}, 1, s});
    }
    if (head) { out.push_back({&m, {&m.fc1}, 1, scale}); out.push_back({&m, {&m.fc2}, 1, scale}); }
}

struct PlaceBench {
    std::vector<BenchItem> cb0, ad;
    double budget_s = 0.25;  // per part and candidate (after one untimed pass)

    // seconds of one pass of a part with the given pool
    static double pass(const std::vector<BenchItem> &items, Pool *p, std::vector<float> &x, std::vector<float> &y) {
        double tot = 0;
        for (const BenchItem &it : items) {
            Model &m = *it.m;
            Pool *old = m.pool;
            const double g0 = m.t_gemv, q0 = m.t_quant;
            m.pool = p;
            const double t0 = now_s();
            for (int r = 0; r < it.reps; r++)
                for (const Lin *L : it.seq) m.linear(*L, x.data(), y.data(), 1);
            tot += (now_s() - t0) * it.scale;
            m.pool = old;
            m.t_gemv = g0;
            m.t_quant = q0;
        }
        return tot;
    }
    static void buffers(const std::vector<BenchItem> &items, std::vector<float> &x, std::vector<float> &y) {
        int64_t K = 64, N = 64;
        for (auto &it : items)
            for (const Lin *L : it.seq) { K = std::max(K, L->K); N = std::max(N, L->N + 64); }
        x.resize(K);
        for (int64_t i = 0; i < K; i++) x[i] = std::sin(0.37f * (float)i) * (i % 97 == 0 ? 6.f : 1.f);
        y.assign(N, 0.f);
    }
    // the fastest of the passes within the budget (one untimed pass first); runs until `until` when given
    static double timed(const std::vector<BenchItem> &items, Pool *p, double budget, double until = 0) {
        std::vector<float> x, y;
        buffers(items, x, y);
        pass(items, p, x, y);
        double best = 1e30;
        const double t_end = until > 0 ? until : now_s() + budget;
        int n = 0;
        do { best = std::min(best, pass(items, p, x, y)); n++; } while (now_s() < t_end || n < 1);
        return best;
    }
    // a pool on cpus, made and used inside its own thread (Pool::start pins the calling thread to cpus[0])
    PassTimes solo(const std::vector<int> &cpus) {
        PassTimes r;
        std::thread th([&]() {
            Pool p;
            p.start((int)cpus.size(), cpus);
            r.cb0 = cb0.empty() ? 0 : timed(cb0, &p, budget_s);
            r.ad = ad.empty() ? 0 : timed(ad, &p, budget_s);
        });
        th.join();
        return r;
    }
    PassTimes duo(const std::vector<int> &c0, const std::vector<int> &ca) {
        PassTimes r;
        // both parts start together and run for the same window (twice the budget: they slow each other down)
        std::atomic<int> ready{0};
        auto run = [&](const std::vector<int> &cpus, const std::vector<BenchItem> &items, double &out) {
            Pool p;
            p.start((int)cpus.size(), cpus);
            std::vector<float> x, y;
            buffers(items, x, y);
            pass(items, &p, x, y);
            ready.fetch_add(1);
            while (ready.load() < 2) {}
            const double t_end = now_s() + 2 * budget_s;
            double best = 1e30;
            do best = std::min(best, pass(items, &p, x, y)); while (now_s() < t_end);
            out = best;
        };
        std::thread a([&]() { run(c0, cb0, r.cb0); });
        std::thread b([&]() { run(ca, ad, r.ad); });
        a.join();
        b.join();
        return r;
    }
};

// Measurements kept between runs: a text file, one fingerprint (hardware, kernels, models), the solo and duo lines.
struct PlaceCache {
    uint64_t fp = 0;
    std::map<std::string, PassTimes> m;
    bool dirty = false;
    static std::string default_path() {
        if (const char *e = getenv("TT_PLACE_CACHE")) return e;
        std::string base;
        if (const char *x = getenv("XDG_CACHE_HOME")) base = x;
        else if (const char *h = getenv("HOME")) base = std::string(h) + "/.cache";
        else return "";
        return base + "/tt_engine/placement.txt";
    }
    bool load(const std::string &path, uint64_t want_fp) {
        m.clear();
        fp = want_fp;
        FILE *f = path.empty() ? nullptr : fopen(path.c_str(), "r");
        if (!f) return false;
        char line[512];
        unsigned long long got = 0;
        bool ok = fgets(line, sizeof line, f) && sscanf(line, "tt_placement 1 %llx", &got) == 1 && got == want_fp;
        while (ok && fgets(line, sizeof line, f)) {
            char key[256];
            double a, b;
            if (sscanf(line, "%255s %lf %lf", key, &a, &b) == 3) m[key] = PassTimes{a, b};
        }
        fclose(f);
        if (!ok) m.clear();
        return ok;
    }
    bool save(const std::string &path) const {
        if (path.empty()) return false;
        const size_t sl = path.rfind('/');
        if (sl != std::string::npos && sl > 0) {  // mkdir -p of the directory
            const std::string dir = path.substr(0, sl);
            for (size_t p = 1; p <= dir.size(); p++)
                if (p == dir.size() || dir[p] == '/') mkdir(dir.substr(0, p).c_str(), 0755);
        }
        const std::string tmp = path + ".part";
        FILE *f = fopen(tmp.c_str(), "w");
        if (!f) return false;
        fprintf(f, "tt_placement 1 %llx\n", (unsigned long long)fp);
        for (auto &kv : m) fprintf(f, "%s %.6g %.6g\n", kv.first.c_str(), kv.second.cb0, kv.second.ad);
        fclose(f);
        return rename(tmp.c_str(), path.c_str()) == 0;
    }
};

// The whole step: measure what choose_placement asks for (or take it from the cache) and choose. kernel_fp: the
// kernels' identity (another kernel family measures again).
static PlaceChoice auto_place(PlaceBench &bench, const PlaceNeeds &needs, const std::string &cache_path, uint64_t kernel_fp,
                              bool remeasure = false, const CpuTopo &topo = cpu_topo(), int *n_measured = nullptr) {
    uint64_t fp = topo.fingerprint() ^ (kernel_fp * 0x9E3779B97F4A7C15ull);
    auto mix = [&](const std::vector<BenchItem> &items) {
        for (auto &it : items) {
            for (const Lin *L : it.seq) { fp = (fp ^ (uint64_t)L->packed_bytes()) * 1099511628211ull; fp = (fp ^ (uint64_t)L->N) * 1099511628211ull; }
            fp = (fp ^ (uint64_t)(it.reps * 1000 + it.scale * 1000)) * 1099511628211ull;
        }
    };
    mix(bench.cb0);
    mix(bench.ad);
    PlaceCache cache;
    if (!remeasure) cache.load(cache_path, fp);
    else cache.fp = fp;
    int measured = 0;
    // free cores per kind as choose_placement sees them: the first t cores of the kind are its pools' cores
    SoloFn solo = [&](int kind, int t, bool smt) {
        char key[64];
        snprintf(key, sizeof key, "solo:k%d:t%d:s%d", kind, t, smt ? 1 : 0);
        auto it = cache.m.find(key);
        if (it != cache.m.end()) return it->second;
        std::vector<int> cpus(topo.kinds[kind].cores.begin(), topo.kinds[kind].cores.begin() + t);
        if (smt) { const std::vector<int> s = smt_siblings(topo, cpus); cpus.insert(cpus.end(), s.begin(), s.end()); }
        const PassTimes r = bench.solo(cpus);
        cache.m[key] = r;
        cache.dirty = true;
        measured++;
        return r;
    };
    DuoFn duo = [&](const std::vector<int> &c0, const std::vector<int> &ca) {
        const std::string key = "duo:" + cpus_str(c0) + ":" + cpus_str(ca);
        auto it = cache.m.find(key);
        if (it != cache.m.end()) return it->second;
        const PassTimes r = bench.duo(c0, ca);
        cache.m[key] = r;
        cache.dirty = true;
        measured++;
        return r;
    };
    PlaceChoice pc = choose_placement(topo, needs, solo, duo);
    if (cache.dirty && !cache.save(cache_path) && !cache_path.empty())
        fprintf(stderr, "[place] cannot write %s (measured again next time)\n", cache_path.c_str());
    if (n_measured) *n_measured = measured;
    return pc;
}
