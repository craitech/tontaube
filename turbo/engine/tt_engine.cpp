// Tontaube codebook model, one-token decode steps on a CPU (NEON on aarch64, scalar elsewhere).
//
// Same function as tontaube/native/lm_kernels.cpp (Decoder::step + audio head) on the release bundle:
//   q4: codes uint8 [N][K/64][32] (byte i: input i low nibble, input i + 32 high nibble), fp16 scale/min per group
//   q8: codes int8 [N][K/128][128] = code - 128, fp16 scale and (shifted) min per group
//   w = code * scale + min. Activations are quantized per 64 inputs to int16 (or int8 with --act 8):
//   sum_k w_k x_k = sum_g scale_g * xscale_g * dot(code, q)_g + min_g * xsum_g
// The int16 activation is split into a signed high and an unsigned low byte so the dot products run on
// SDOT/UDOT (USDOT for q8): dot = 256 * dot(code, hi) + dot(code, lo), exact. Without USDOT (no i8mm) the q8 low
// byte goes through SDOT as (lo - 128) and the group's code sum is added back: 128 * sum(code), still exact.
//
// One binary for several CPUs. The base instruction set is armv8.2-a+dotprod+fp16 (every Pixel from the 6 on); the
// kernels that need i8mm (USDOT, USMMLA, SMMLA) or fp16fml (FMLAL) carry a target attribute (TT_I8MM, TT_FHM) and are
// reached only after a runtime check (getauxval: HWCAP2_I8MM, HWCAP_ASIMDFHM, see cpu_features()). The defaults:
//   i8mm: --kernel mm, int8 value cache (v8)   no i8mm: --kernel neon (SDOT/UDOT), fp16 value cache
//   fhm:  attention scores with FMLAL (fml)    no fhm:   fp32 scores
// x86 (CPUID + XGETBV): linear layers with VPMADDWD (AVX2, the baseline), VPDPWSSD on ymm (AVX-VNNI) or on zmm
// (AVX512-VNNI, 16 rows per vector), attention and the activation quantizer with AVX2; all of them bit-identical to the
// scalar path of the desktop build (x86_gemv.inc). --kernel avx2|avxvnni|avx512|scalar; "neon" = the CPU's best.
// The switches below can force a family the CPU has; one it lacks is refused (warning, falls back), never SIGILL.
// The chosen paths are printed at start ([cpu] ...).
//
//   tt_run model.bin calls.bin [out.bin] [--threads N] [--cpus 8,4,5,6,7] [--act 16|8] [--kernel mm|neon|scalar|avx2|..]
//          [--calls a:b] [--max-steps N] [--chunk Q] [--pf BYTES] [--prefill-batch M] [--pace HZ] [--progress N]
//          [--v8 0|1] [--fml 0|1] [--usdot 0|1] [--membench]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <linux/futex.h>
#include <time.h>
#include <unistd.h>

#ifdef __aarch64__
#include <arm_neon.h>
#include <sys/auxv.h>
typedef __fp16 kv_t;
#ifndef HWCAP_ASIMDHP
#define HWCAP_ASIMDHP (1 << 10)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#ifndef HWCAP_ASIMDFHM
#define HWCAP_ASIMDFHM (1 << 23)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
// Functions that use instructions beyond the base flags (-march=armv8.2-a+dotprod+fp16). Call them only when
// cpu_features() says the CPU has the extension. Both clang (NDK) and gcc accept this spelling.
#define TT_I8MM __attribute__((target("arch=armv8.2-a+dotprod+fp16+i8mm")))
#define TT_FHM __attribute__((target("arch=armv8.2-a+dotprod+fp16+fp16fml")))
#else
#include <cpuid.h>
#include <immintrin.h>
typedef float kv_t;
// x86: the base flags only need what the scalar path uses (F16C for h2f: -mf16c at least; the desktop build uses
// -march=native); the SIMD kernels carry a target attribute and are reached only after a run-time check
// (cpu_features(): CPUID + XGETBV), like the i8mm / fp16fml ones on ARM.
#define TT_AVX2 __attribute__((target("avx2,fma,f16c")))
#define TT_AVXVNNI __attribute__((target("avxvnni,avx2,fma,f16c")))
#define TT_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")))
#endif

static const int AG = 64;   // activation quantization group
static const int HD = 128;  // head dim
#ifndef __aarch64__
static const int MB = 8;  // largest prompt-processing batch
#endif

static double now_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline float h2f(uint16_t h) {
#ifdef __aarch64__
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
#else
    return _cvtsh_ss(h);
#endif
}

// Position of value element (column d, row j) in a head's transposed int8 value cache (see attn_values8).
static inline size_t v8_index(int64_t S, int d, int64_t j) {
    return ((((size_t)(d >> 4) * (S / 8) + (j >> 3)) * 8 + ((d >> 1) & 7)) * 16) + (d & 1) * 8 + (j & 7);
}

// ---------------------------------------------------------------- CPU topology (sysfs: Linux and Android)
// The online cpus, their physical core (SMT siblings share one), cpuinfo_max_freq and (ARM) cpu_capacity. Kinds: groups
// of equal (capacity, max frequency), fastest first by those numbers (placement.h measures them). A machine that
// reports neither (many VMs) is one kind. Every pool of the engine stays on one kind (placement.h).
static std::string sysfs_read(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (!f) return "";
    char buf[4096];
    const size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}
// "0-3,6,8-9" -> {0, 1, 2, 3, 6, 8, 9}
static std::vector<int> parse_cpu_list(const std::string &s) {
    std::vector<int> out;
    size_t p = 0;
    while (p < s.size()) {
        char *e = nullptr;
        const long a = strtol(s.c_str() + p, &e, 10);
        if (e == s.c_str() + p) break;
        long b = a;
        p = e - s.c_str();
        if (p < s.size() && s[p] == '-') { b = strtol(s.c_str() + p + 1, &e, 10); p = e - s.c_str(); }
        for (long c = a; c <= b && c - a < 4096; c++) out.push_back((int)c);
        if (p < s.size() && s[p] == ',') p++;
        else break;
    }
    return out;
}

struct CpuTopo {
    struct Cpu { int id = 0, core = 0, smt = 0, kind = 0; int64_t max_khz = 0, capacity = 0; };
    // cores: the first hardware thread of each physical core of the kind, in cpu order; smt: the other threads
    struct Kind { int64_t max_khz = 0, capacity = 0; std::vector<int> cores, smt; };
    std::vector<Cpu> cpus;
    std::vector<Kind> kinds;
    std::string model;  // /proc/cpuinfo: "model name" (x86) or the distinct "CPU part" values (ARM)

    const Cpu *find(int id) const {
        for (auto &c : cpus) if (c.id == id) return &c;
        return nullptr;
    }
    int kind_of(int id) const { const Cpu *c = find(id); return c ? c->kind : -1; }
    // groups cpus into kinds (call after filling cpus: id, core, smt, max_khz, capacity)
    void group() {
        kinds.clear();
        std::vector<std::pair<int64_t, int64_t>> keys;
        for (auto &c : cpus) {
            const std::pair<int64_t, int64_t> k(c.capacity, c.max_khz);
            if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end(), [](const std::pair<int64_t, int64_t> &a, const std::pair<int64_t, int64_t> &b) {
            return a.first != b.first ? a.first > b.first : a.second > b.second;
        });
        kinds.resize(keys.size());
        for (size_t k = 0; k < keys.size(); k++) { kinds[k].capacity = keys[k].first; kinds[k].max_khz = keys[k].second; }
        for (auto &c : cpus) {
            c.kind = (int)(std::find(keys.begin(), keys.end(), std::make_pair(c.capacity, c.max_khz)) - keys.begin());
            (c.smt == 0 ? kinds[c.kind].cores : kinds[c.kind].smt).push_back(c.id);
        }
    }
    // allowed: when given, only these cpus (cpu_topo: the process's affinity at start and TT_CPUS)
    static CpuTopo read(const std::string &root = "/sys/devices/system/cpu", const std::vector<int> *allowed = nullptr) {
        CpuTopo t;
        std::vector<int> ids = parse_cpu_list(sysfs_read(root + "/online"));
        if (ids.empty()) for (long i = 0; i < sysconf(_SC_NPROCESSORS_ONLN); i++) ids.push_back((int)i);
        if (allowed && !allowed->empty()) {
            std::vector<int> keep;
            for (int id : ids) if (std::find(allowed->begin(), allowed->end(), id) != allowed->end()) keep.push_back(id);
            if (!keep.empty()) ids = keep;
        }
        for (int id : ids) {
            Cpu c;
            c.id = id;
            const std::string d = root + "/cpu" + std::to_string(id);
            c.max_khz = atoll(sysfs_read(d + "/cpufreq/cpuinfo_max_freq").c_str());
            c.capacity = atoll(sysfs_read(d + "/cpu_capacity").c_str());
            const std::vector<int> sib = parse_cpu_list(sysfs_read(d + "/topology/thread_siblings_list"));
            std::vector<int> sb;  // the siblings among the cpus used
            for (int x : sib) if (std::find(ids.begin(), ids.end(), x) != ids.end()) sb.push_back(x);
            c.core = sb.empty() ? id : sb[0];
            c.smt = (int)(std::find(sb.begin(), sb.end(), id) - sb.begin());
            if (c.smt >= (int)sb.size()) c.smt = 0;
            t.cpus.push_back(c);
        }
        t.group();
        // the CPU's name, for the placement cache's fingerprint
        FILE *f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char line[512];
            std::vector<std::string> parts;
            while (fgets(line, sizeof line, f)) {
                std::string s(line);
                const size_t c = s.find(':');
                if (c == std::string::npos) continue;
                std::string key = s.substr(0, c), val = s.substr(c + 1);
                while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
                while (!val.empty() && (val.back() == '\n' || val.back() == ' ')) val.pop_back();
                while (!val.empty() && val[0] == ' ') val.erase(0, 1);
                if (key == "model name" && t.model.empty()) t.model = val;
                if (key == "CPU part" && std::find(parts.begin(), parts.end(), val) == parts.end()) parts.push_back(val);
            }
            fclose(f);
            if (t.model.empty()) for (auto &p : parts) t.model += (t.model.empty() ? "parts " : ",") + p;
        }
        return t;
    }
    // one line: kinds with their cpus, e.g. "3 kinds: [6,7] 2850 MHz cap 1024 | [4,5] 2350 MHz | [0-3] 1803 MHz"
    std::string describe() const {
        std::string s = std::to_string(cpus.size()) + " cpus, " + std::to_string(kinds.size()) + (kinds.size() == 1 ? " kind:" : " kinds:");
        for (size_t k = 0; k < kinds.size(); k++) {
            s += k ? " |" : "";
            s += " cores";
            for (size_t i = 0; i < kinds[k].cores.size(); i++) s += (i ? "," : " ") + std::to_string(kinds[k].cores[i]);
            if (!kinds[k].smt.empty()) {
                s += " (+smt";
                for (size_t i = 0; i < kinds[k].smt.size(); i++) s += (i ? "," : " ") + std::to_string(kinds[k].smt[i]);
                s += ")";
            }
            if (kinds[k].max_khz) s += " " + std::to_string(kinds[k].max_khz / 1000) + " MHz";
            if (kinds[k].capacity) s += " cap " + std::to_string(kinds[k].capacity);
        }
        return s;
    }
    uint64_t fingerprint() const {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const void *p, size_t n) { for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t *)p)[i]; h *= 1099511628211ull; } };
        mix(model.data(), model.size());
        for (auto &c : cpus) { mix(&c.id, 4); mix(&c.core, 4); mix(&c.max_khz, 8); mix(&c.capacity, 8); }
        return h;
    }
};
// The cpus this process may use: its affinity when it started (taken before main, before any pool pins a thread; a
// cpuset, taskset or container limits it) and, if set, the environment variable TT_CPUS ("0-3,6": a shared machine
// gives the engine part of its cpus; the placement then measures and uses only these).
static std::vector<int> start_affinity() {
    std::vector<int> v;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &set)) v.push_back(c);
    return v;
}
static const std::vector<int> g_start_affinity = start_affinity();
static const CpuTopo &cpu_topo() {
    static const CpuTopo t = []() {
        std::vector<int> allowed = g_start_affinity;
        if (const char *e = getenv("TT_CPUS")) {
            const std::vector<int> env = parse_cpu_list(e);
            std::vector<int> both;
            for (int c : env) if (allowed.empty() || std::find(allowed.begin(), allowed.end(), c) != allowed.end()) both.push_back(c);
            if (!both.empty()) allowed = both;
        }
        return CpuTopo::read("/sys/devices/system/cpu", &allowed);
    }();
    return t;
}

// ---------------------------------------------------------------- thread pool (dynamic chunks, spinning workers)
static double g_spin_s = 3e-3;  // workers spin this long after a region before they sleep

// Work items 0..total-1 are claimed in chunks from the front by the fast threads. Slow threads (little cores) join
// only regions that allow it and claim small chunks from the back, so the end of a region never waits long for them.
// Slow: a worker on the machine's slowest core kind in a pool that also has cores of a faster kind (CpuTopo; on the
// Pixels exactly the former rule "cpu < 4"). A pool on one kind (what placement.h makes) has no slow threads.
struct Pool {
    int n = 1;
    std::vector<pthread_t> th;
    std::vector<int> cpus;
    std::vector<char> slow_flag;  // per worker id
    std::atomic<uint32_t> epoch{0}, epoch_slow{0};  // slow threads watch epoch_slow (bumped for regions they join)
    std::atomic<uint64_t> range{0};  // (front << 32) | back: unclaimed items are front..back-1
    std::atomic<int> pending{0}, sleepers{0}, active{1 << 20};  // threads with id >= active sit regions out
    std::atomic<bool> stop{false}, slow_on{true};
    std::atomic<int> slow_div{8};  // slow threads claim chunk / slow_div items at a time
    int64_t chunk = 1;
    int n_slow = 0;
    const std::function<void(int64_t, int64_t)> *fn = nullptr;
    // another pool that takes over the regions while *use_alt is set (the decoder is
    // running on cores this pool also uses: the chain then runs on the alt pool's cores only; every parallel region
    // is complete when run() returns, so the switch is safe between regions), workers with id >= nice_from run at
    // nice nice_val, and every worker records its tid and whether its pin held (verified with sched_getaffinity).
    Pool *alt = nullptr;
    const std::atomic<bool> *use_alt = nullptr;
    int nice_from = -1, nice_val = 0;
    std::vector<int> tids = std::vector<int>(64, 0), pin_ok = std::vector<int>(64, -1);

    // pins the calling thread to one cpu; returns true when the kernel's mask is exactly that cpu afterwards
    static bool pin(int cpu) {
        if (cpu < 0) return true;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof(set), &set) != 0) return false;
        cpu_set_t got;
        CPU_ZERO(&got);
        return sched_getaffinity(0, sizeof(got), &got) == 0 && CPU_COUNT(&got) == 1 && CPU_ISSET(cpu, &got);
    }
    bool is_slow(int id) const { return id < (int)slow_flag.size() && slow_flag[id]; }
    static std::vector<char> slow_flags(const std::vector<int> &cpu_list, const CpuTopo &topo = cpu_topo()) {
        std::vector<char> f(cpu_list.size(), 0);
        const int slowest = (int)topo.kinds.size() - 1;
        if (slowest < 1) return f;
        bool faster = false;
        for (int c : cpu_list) { const int k = topo.kind_of(c); faster |= k >= 0 && k < slowest; }
        if (!faster) return f;
        for (size_t i = 0; i < cpu_list.size(); i++) f[i] = topo.kind_of(cpu_list[i]) == slowest;
        return f;
    }
    struct Arg { Pool *p; int id; };
    static void *entry(void *a) {
        Arg *arg = (Arg *)a;
        Pool *p = arg->p;
        const bool pinned = pin(arg->id < (int)p->cpus.size() ? p->cpus[arg->id] : -1);
        const int arg_id = arg->id;
        if (arg_id < 64) {
            const int tid = (int)syscall(SYS_gettid);
            p->tids[arg_id] = tid;
            p->pin_ok[arg_id] = pinned ? 1 : 0;
            char nm[16];
            snprintf(nm, sizeof nm, "tt%dc%d", arg_id, arg_id < (int)p->cpus.size() ? p->cpus[arg_id] : -1);
            prctl(PR_SET_NAME, nm);
            if (p->nice_from >= 0 && arg_id >= p->nice_from) setpriority(PRIO_PROCESS, tid, p->nice_val);
        }
        const bool slow = p->is_slow(arg_id);
        delete arg;
        std::atomic<uint32_t> &ep = slow ? p->epoch_slow : p->epoch;
        uint32_t seen = 0;
        for (;;) {
            // Decode has a parallel region every few hundred microseconds: spin, sleep only when idle for ms.
            double t_idle = 0;
            for (uint32_t spins = 0; ep.load(std::memory_order_acquire) == seen; spins++) {
                if (p->stop.load(std::memory_order_relaxed)) return nullptr;
                if ((spins & 1023) == 1023) {
                    const double t = now_s();
                    if (t_idle == 0) t_idle = t;
                    else if (t - t_idle > g_spin_s) {
                        p->sleepers.fetch_add(1);
                        syscall(SYS_futex, (uint32_t *)&ep, FUTEX_WAIT, seen, nullptr, nullptr, 0);
                        p->sleepers.fetch_sub(1);
                        t_idle = 0;
                    }
                }
            }
            seen = ep.load(std::memory_order_acquire);
            if (p->stop.load()) return nullptr;
            if (slow) p->work_back();
            else if (arg_id < p->active.load(std::memory_order_relaxed)) p->work_front();
            p->pending.fetch_sub(1, std::memory_order_release);
        }
    }
    void start(int threads, const std::vector<int> &cpu_list) {
        n = std::max(1, threads);
        cpus = cpu_list;
        slow_flag = slow_flags(cpus);
        for (int i = 1; i < n; i++) n_slow += is_slow(i);
        if (!cpus.empty()) { pin_ok[0] = pin(cpus[0]) ? 1 : 0; tids[0] = (int)syscall(SYS_gettid); }
        for (int i = 1; i < n; i++) {
            pthread_t t;
            pthread_create(&t, nullptr, entry, new Arg{this, i});
            th.push_back(t);
        }
    }
    void work_front() {
        uint64_t st = range.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t f = st >> 32, b = st & 0xffffffffu;
            if (f >= b) break;
            const uint64_t e = std::min<uint64_t>(f + (uint64_t)chunk, b);
            if (!range.compare_exchange_weak(st, (e << 32) | b, std::memory_order_relaxed)) continue;
            (*fn)((int64_t)f, (int64_t)e);
            st = range.load(std::memory_order_relaxed);
        }
    }
    void work_back() {
        const uint64_t c = (uint64_t)std::max<int64_t>(1, chunk / slow_div.load(std::memory_order_relaxed));
        uint64_t st = range.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t f = st >> 32, b = st & 0xffffffffu;
            if (f >= b) break;
            const uint64_t nb = b - f > c ? b - c : f;
            if (!range.compare_exchange_weak(st, (f << 32) | nb, std::memory_order_relaxed)) continue;
            (*fn)((int64_t)nb, (int64_t)b);
            st = range.load(std::memory_order_relaxed);
        }
    }
    // slow: little cores may help (large regions of many small independent items only)
    void run(int64_t total_, int64_t chunk_, const std::function<void(int64_t, int64_t)> &f, bool slow = false) {
        if (alt && use_alt && use_alt->load(std::memory_order_relaxed)) { alt->run(total_, chunk_, f, slow); return; }
        if (n == 1 || total_ <= chunk_) { f(0, total_); return; }
        fn = &f;
        chunk = chunk_;
        const bool with_slow = slow && n_slow > 0 && slow_on.load(std::memory_order_relaxed);
        range.store((uint64_t)total_);
        pending.store(n - 1 - (with_slow ? 0 : n_slow));
        epoch.fetch_add(1, std::memory_order_release);
        if (with_slow) epoch_slow.fetch_add(1, std::memory_order_release);
        if (sleepers.load() > 0) {
            syscall(SYS_futex, (uint32_t *)&epoch, FUTEX_WAKE, 1 << 30, nullptr, nullptr, 0);
            if (with_slow) syscall(SYS_futex, (uint32_t *)&epoch_slow, FUTEX_WAKE, 1 << 30, nullptr, nullptr, 0);
        }
        work_front();
        while (pending.load(std::memory_order_acquire) > 0) {}
    }
    ~Pool() {
        stop.store(true);
        epoch.fetch_add(1);
        epoch_slow.fetch_add(1);
        syscall(SYS_futex, (uint32_t *)&epoch, FUTEX_WAKE, 1 << 30, nullptr, nullptr, 0);
        syscall(SYS_futex, (uint32_t *)&epoch_slow, FUTEX_WAKE, 1 << 30, nullptr, nullptr, 0);
        for (auto t : th) pthread_join(t, nullptr);
    }
};

// ---------------------------------------------------------------- model file
struct Tensor { int dtype = 0, ndim = 0; uint64_t dims[4] = {0, 0, 0, 0}; const uint8_t *p = nullptr; uint64_t nbytes = 0; };

struct File {
    std::map<std::string, Tensor> t;
    const uint8_t *base = nullptr;
    size_t size = 0;
    bool open(const char *path) {
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        fstat(fd, &st);
        size = st.st_size;
        base = (const uint8_t *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED || memcmp(base, "TTLM0001", 8)) return false;
        uint32_t n;
        memcpy(&n, base + 8, 4);
        const uint8_t *e = base + 16;
        for (uint32_t i = 0; i < n; i++, e += 104) {
            Tensor x;
            uint32_t dt, nd;
            uint64_t off;
            memcpy(&dt, e + 48, 4);
            memcpy(&nd, e + 52, 4);
            memcpy(x.dims, e + 56, 32);
            memcpy(&off, e + 88, 8);
            memcpy(&x.nbytes, e + 96, 8);
            x.dtype = dt;
            x.ndim = nd;
            x.p = base + off;
            t[std::string((const char *)e)] = x;
        }
        return true;
    }
    const Tensor &get(const std::string &name) const {
        auto it = t.find(name);
        if (it == t.end()) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(2); }
        return it->second;
    }
    bool has(const std::string &name) const { return t.count(name) > 0; }
};

static void *big_alloc(size_t bytes) {
    const size_t sz = (bytes + (2u << 20) - 1) & ~((size_t)(2u << 20) - 1);
    void *p = mmap(nullptr, sz + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "alloc of %zu MiB failed\n", bytes >> 20); exit(2); }
    void *a = (void *)(((uintptr_t)p + (2u << 20) - 1) & ~((uintptr_t)(2u << 20) - 1));
#ifdef MADV_HUGEPAGE
    madvise(a, sz, MADV_HUGEPAGE);
#endif
    return a;
}

// ---------------------------------------------------------------- linear layers
struct Lin {
    int kind = 0;  // 0 q4, 1 q8, 2 dense fp32 (file entry <name>.w [N][K])
    int64_t N = 0, K = 0, G = 0, NQ = 0;
    const float *wf = nullptr;
    const uint8_t *codes = nullptr;
    const uint16_t *scales = nullptr, *mins = nullptr;
    const float *bias = nullptr;
    uint8_t *packed = nullptr;  // [quad][group]{codes[4][32 or 128], fp16 scales[4], fp16 mins[4]}
    int16_t *wsum = nullptr;    // q8, pack(): per quad, activation group (64 inputs) and row the sum of the 64 codes
                                // [quad][2 * G][4]; the SDOT-only q8 kernels add 128 * it back (see gemv_q8_neon_sdot)
    int xvr = 0;                // pack_x86(): rows per block (8 or 16; 0: not packed for x86), NB blocks
    int64_t NB = 0;
    int64_t stride() const { return kind == 0 ? 144 : 528; }

    void load(const File &f, const std::string &name) {
        if (f.has(name + ".w")) {
            const Tensor &w = f.get(name + ".w");
            kind = 2;
            N = w.dims[0];
            K = w.dims[1];
            wf = (const float *)w.p;
            bias = f.has(name + ".bias") ? (const float *)f.get(name + ".bias").p : nullptr;
            return;
        }
        const Tensor &c = f.get(name + ".codes");
        kind = c.dtype == 0 ? 0 : 1;
        N = c.dims[0];
        G = c.dims[1];
        K = G * (kind == 0 ? 64 : 128);
        codes = c.p;
        scales = (const uint16_t *)f.get(name + ".scales").p;
        mins = (const uint16_t *)f.get(name + ".mins").p;
        bias = f.has(name + ".bias") ? (const float *)f.get(name + ".bias").p : nullptr;
    }
    // Rows in quads, one contiguous stream per quad: every core reads one sequential stream.
    void pack() {
        NQ = (N + 3) / 4;
        if (kind == 2) return;
        const int64_t cb = kind == 0 ? 32 : 128, st = stride();
        packed = (uint8_t *)big_alloc(NQ * G * st);
        for (int64_t q = 0; q < NQ; q++)
            for (int64_t g = 0; g < G; g++) {
                uint8_t *d = packed + (q * G + g) * st;
                for (int r = 0; r < 4; r++) {
                    const int64_t n = q * 4 + r;
                    uint16_t s = 0, m = 0;
                    if (n < N) {
                        memcpy(d + r * cb, codes + (n * G + g) * cb, cb);
                        s = scales[n * G + g];
                        m = mins[n * G + g];
                    } else {
                        memset(d + r * cb, 0, cb);
                    }
                    memcpy(d + 4 * cb + 2 * r, &s, 2);
                    memcpy(d + 4 * cb + 8 + 2 * r, &m, 2);
                }
            }
        if (kind == 1) {
            wsum = (int16_t *)malloc((size_t)NQ * G * 2 * 4 * sizeof(int16_t));  // small: no huge pages (never freed, like packed)
            for (int64_t q = 0; q < NQ; q++)
                for (int64_t ga = 0; ga < 2 * G; ga++)
                    for (int r = 0; r < 4; r++) {
                        const int8_t *c = (const int8_t *)(packed + (q * G + ga / 2) * st) + r * 128 + (ga & 1) * 64;
                        int32_t t = 0;
                        for (int k = 0; k < 64; k++) t += c[k];
                        wsum[(q * 2 * G + ga) * 4 + r] = (int16_t)t;  // |t| <= 64 * 128
                    }
        }
    }
    // Layout of the matrix-multiply kernels: per quad and group, for each row pair (r, r + 1) chunks of 16 bytes =
    // 8 code bytes of row r then the same 8 of row r + 1 (one USMMLA/SMMLA operand); then scales[4], mins[4].
    void pack_mm() {
        NQ = (N + 3) / 4;
        if (kind == 2) return;
        const int64_t cb = kind == 0 ? 32 : 128, st = stride();
        packed = (uint8_t *)big_alloc(NQ * G * st);
        for (int64_t q = 0; q < NQ; q++)
            for (int64_t g = 0; g < G; g++) {
                uint8_t *d = packed + (q * G + g) * st;
                for (int pr = 0; pr < 2; pr++)
                    for (int64_t c = 0; c < cb / 8; c++)
                        for (int k = 0; k < 2; k++) {
                            const int64_t n = q * 4 + pr * 2 + k;
                            uint8_t *dst = d + pr * 2 * cb + c * 16 + k * 8;
                            if (n < N) memcpy(dst, codes + (n * G + g) * cb + c * 8, 8);
                            else memset(dst, 0, 8);
                        }
                for (int r = 0; r < 4; r++) {
                    const int64_t n = q * 4 + r;
                    const uint16_t sc = n < N ? scales[n * G + g] : 0, mn = n < N ? mins[n * G + g] : 0;
                    memcpy(d + 4 * cb + 2 * r, &sc, 2);
                    memcpy(d + 4 * cb + 8 + 2 * r, &mn, 2);
                }
            }
    }
    // The x86 layout (x86_gemv.inc): blocks of vr rows, one row per 32-bit lane; per block and group the codes in
    // chunks of one 32-bit word per row (q4: 8 chunks of 8 inputs, nibble p of the low / high half = input 2p / 2p + 1;
    // q8: 32 chunks of 4 inputs, bytes c0 c2 c1 c3), then fp16 scales[vr], fp16 mins[vr].
    void pack_x86(int vr) {
        if (kind == 2) return;
        xvr = vr;
        NB = (N + vr - 1) / vr;
        NQ = (N + 3) / 4;
        const int64_t rec = (kind == 0 ? 36 : 132) * vr;
        packed = (uint8_t *)big_alloc((size_t)(NB * G * rec));
        // q4: 8 code bytes (low nibbles = inputs 0..7 of a chunk) -> the chunk's word
        auto q4_word = [](uint64_t v) {
            const uint64_t m = 0x000F000F000F000Full;
            uint64_t e = v & m, o = (v >> 8) & m;  // inputs 0, 2, 4, 6 / 1, 3, 5, 7 at bits 0, 16, 32, 48
            e |= e >> 12;
            o |= o >> 12;
            return (uint32_t)((e & 0xFF) | ((e >> 24) & 0xFF00)) | (uint32_t)((o & 0xFF) | ((o >> 24) & 0xFF00)) << 16;
        };
        auto blocks = [&](int64_t b0, int64_t b1) {
            for (int64_t b = b0; b < b1; b++)
                for (int64_t g = 0; g < G; g++) {
                    uint8_t *d = packed + (b * G + g) * rec;
                    for (int r = 0; r < vr; r++) {
                        const int64_t n = b * vr + r;
                        uint16_t s = 0, m = 0;
                        if (n < N) { s = scales[n * G + g]; m = mins[n * G + g]; }
                        if (kind == 0) {
                            uint64_t v[4] = {0, 0, 0, 0};
                            if (n < N) memcpy(v, codes + (n * G + g) * 32, 32);
                            for (int ch = 0; ch < 8; ch++) {
                                const uint32_t w = q4_word(ch < 4 ? v[ch] : v[ch - 4] >> 4);
                                memcpy(d + (ch * vr + r) * 4, &w, 4);
                            }
                            memcpy(d + 32 * vr + 2 * r, &s, 2);
                            memcpy(d + 34 * vr + 2 * r, &m, 2);
                        } else {
                            uint32_t v[32];
                            if (n < N) memcpy(v, codes + (n * G + g) * 128, 128);
                            else memset(v, 0, sizeof v);
                            for (int ch = 0; ch < 32; ch++) {  // bytes c0 c1 c2 c3 -> c0 c2 c1 c3
                                const uint32_t x = v[ch], w = (x & 0xFF0000FFu) | ((x >> 8) & 0xFF00u) | ((x << 8) & 0xFF0000u);
                                memcpy(d + (ch * vr + r) * 4, &w, 4);
                            }
                            memcpy(d + 128 * vr + 2 * r, &s, 2);
                            memcpy(d + 130 * vr + 2 * r, &m, 2);
                        }
                    }
                }
        };
        // a one-time cost at load: spread over the cpus this process may use (at most 8 threads)
        cpu_set_t set;
        CPU_ZERO(&set);
        const int ncpu = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;
        const int nt = (int)std::max<int64_t>(1, std::min<int64_t>({8, ncpu, NB * G * rec >> 22}));
        std::vector<std::thread> th;
        for (int t = 1; t < nt; t++) th.emplace_back(blocks, NB * t / nt, NB * (t + 1) / nt);
        blocks(0, NB / nt);
        for (auto &x : th) x.join();
    }
    size_t packed_bytes() const {
        return kind == 2 ? (size_t)N * K * 4 : xvr ? (size_t)(NB * G * (kind == 0 ? 36 : 132) * xvr) : NQ * G * stride();
    }

    // Coarse copy of a q8 layer in the q4 format: code4 = (code8 + 128) >> 4, so w ~ code4 * (16 s) + (min - 120 s).
    // Owns its arrays (never freed: lives as long as the model).
    static uint16_t f2h(float f) {
#ifdef __aarch64__
        const __fp16 v = (__fp16)f;
        uint16_t h;
        memcpy(&h, &v, 2);
        return h;
#else
        return _cvtss_sh(f, 0);
#endif
    }
    void coarse_of(const Lin &src) {
        kind = 0;
        N = src.N;
        K = src.K;
        G = K / 64;
        bias = src.bias;
        uint8_t *c = (uint8_t *)big_alloc((size_t)N * G * 32);
        uint16_t *sc = (uint16_t *)big_alloc((size_t)N * G * 2), *mn = (uint16_t *)big_alloc((size_t)N * G * 2);
        for (int64_t n = 0; n < N; n++)
            for (int64_t g = 0; g < G; g++) {
                const int8_t *s8 = (const int8_t *)src.codes + (n * src.G + g / 2) * 128 + (g & 1) * 64;
                for (int k = 0; k < 32; k++)
                    c[(n * G + g) * 32 + k] = (uint8_t)(((s8[k] + 128) >> 4) | (((s8[k + 32] + 128) >> 4) << 4));
                const float s = h2f(src.scales[n * src.G + g / 2]), m = h2f(src.mins[n * src.G + g / 2]);
                sc[n * G + g] = f2h(16.f * s);
                mn[n * G + g] = f2h(m - 120.f * s);
            }
        codes = c;
        scales = sc;
        mins = mn;
    }
};

struct Act {  // quantized activations of one row
    std::vector<int16_t> q;
    std::vector<int8_t> hi;
    std::vector<uint8_t> lo;
    std::vector<int8_t> hl;  // mm kernels: per 8 inputs 8 high bytes then 8 low bytes, q = 256 * hi + lo, both signed
    std::vector<float> s, xs;
    void resize(int64_t K) {
        q.resize(K); hi.resize(K + 64); lo.resize(K + 64); hl.resize(2 * K + 64); s.resize(K / AG); xs.resize(K / AG);
    }
};

// mm: balanced split for USMMLA/SMMLA (hi = round(q / 256) must fit int8, so |q| <= 32639).
static void quantize(const float *x, int64_t K, Act &a, int bits, bool mm = false) {
    const float qmax = bits == 8 ? 127.f : mm ? 32639.f : 32767.f;
    for (int64_t g = 0; g < K / AG; g++) {
        const float *v = x + g * AG;
#ifdef __aarch64__
        float32x4_t mx = vdupq_n_f32(0.f);
        for (int k = 0; k < AG; k += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(v + k)));
        const float amax = vmaxvq_f32(mx);
        const float inv = amax > 0.f ? qmax / amax : 0.f;
        int32x4_t sum = vdupq_n_s32(0);
        for (int k = 0; k < AG; k += 8) {
            const int32x4_t c0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + k), inv));
            const int32x4_t c1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + k + 4), inv));
            sum = vaddq_s32(sum, vaddq_s32(c0, c1));
            const int16x8_t c = vcombine_s16(vqmovn_s32(c0), vqmovn_s32(c1));
            vst1q_s16(a.q.data() + g * AG + k, c);
            if (mm) {
                vst1_s8(a.hl.data() + (g * AG + k) * 2, vrshrn_n_s16(c, 8));
                vst1_s8(a.hl.data() + (g * AG + k) * 2 + 8, vmovn_s16(c));
            } else if (bits == 8) {
                vst1_s8(a.hi.data() + g * AG + k, vmovn_s16(c));
            } else {
                vst1_s8(a.hi.data() + g * AG + k, vshrn_n_s16(c, 8));
                vst1_u8(a.lo.data() + g * AG + k, vreinterpret_u8_s8(vmovn_s16(c)));
            }
        }
        const float sc = amax / qmax;
        a.s[g] = sc;
        a.xs[g] = sc * (float)vaddvq_s32(sum);
#else
        float amax = 0.f;
        for (int k = 0; k < AG; k++) amax = std::max(amax, std::fabs(v[k]));
        const float sc = amax / qmax, inv = amax > 0.f ? qmax / amax : 0.f;
        int64_t sum = 0;
        for (int k = 0; k < AG; k++) {
            int c = (int)std::nearbyint(v[k] * inv);
            c = std::max(-(int)qmax, std::min((int)qmax, c));
            a.q[g * AG + k] = (int16_t)c;
            sum += c;
        }
        a.s[g] = sc;
        a.xs[g] = sc * (float)sum;
#endif
    }
}

// Reference kernels on the file layout (also the desktop build's kernels).
static void gemv_scalar(const Lin &L, const Act &a, float *y, int64_t n0, int64_t n1) {
    const int16_t *q = a.q.data();
    for (int64_t n = n0; n < n1; n++) {
        float acc = 0.f, mt = 0.f;
        if (L.kind == 0) {
            const uint8_t *row = L.codes + n * L.G * 32;
            for (int64_t g = 0; g < L.G; g++) {
                const uint8_t *c = row + g * 32;
                const int16_t *xq = q + g * AG;
                int32_t d = 0;
                for (int k = 0; k < 32; k++) d += (c[k] & 15) * xq[k] + (c[k] >> 4) * xq[k + 32];
                acc += (float)d * (h2f(L.scales[n * L.G + g]) * a.s[g]);
                mt += h2f(L.mins[n * L.G + g]) * a.xs[g];
            }
        } else {
            const int8_t *row = (const int8_t *)L.codes + n * L.G * 128;
            for (int64_t g = 0; g < L.G; g++) {
                const float ws = h2f(L.scales[n * L.G + g]), wm = h2f(L.mins[n * L.G + g]);
                for (int h = 0; h < 2; h++) {
                    const int8_t *c = row + g * 128 + h * 64;
                    const int16_t *xq = q + (g * 2 + h) * AG;
                    int32_t d = 0;
                    for (int k = 0; k < 64; k++) d += c[k] * xq[k];
                    acc += (float)d * (ws * a.s[g * 2 + h]);
                    mt += wm * a.xs[g * 2 + h];
                }
            }
        }
        y[n] = acc + mt + (L.bias ? L.bias[n] : 0.f);
    }
}

#ifdef __aarch64__
static int g_pf = 0;  // software prefetch distance in bytes (0: off; no gain measured on the Pixel 8)

// q4, quads q0..q1-1 of the packed stream. bits 16: hi/lo bytes; bits 8: hi only.
static void gemv_q4_neon(const Lin &L, const Act &a, float *y, int64_t q0, int64_t q1, int bits) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8_t *hi = a.hi.data();
    const uint8_t *lo = a.lo.data();
    const float *as = a.s.data(), *xs = a.xs.data();
    const int64_t G = L.G;
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 144;
        float32x4_t yv = vdupq_n_f32(0.f), ym = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 144) {
            __builtin_prefetch(p + g_pf);
            __builtin_prefetch(p + g_pf + 64);
            __builtin_prefetch(p + g_pf + 128);
            const int8x16_t h0 = vld1q_s8(hi + g * 64), h1 = vld1q_s8(hi + g * 64 + 16);
            const int8x16_t h2 = vld1q_s8(hi + g * 64 + 32), h3 = vld1q_s8(hi + g * 64 + 48);
            int32x4_t t[4];
            if (bits == 16) {
                const uint8x16_t l0 = vld1q_u8(lo + g * 64), l1 = vld1q_u8(lo + g * 64 + 16);
                const uint8x16_t l2 = vld1q_u8(lo + g * 64 + 32), l3 = vld1q_u8(lo + g * 64 + 48);
                for (int r = 0; r < 4; r++) {
                    const uint8x16_t c0 = vld1q_u8(p + r * 32), c1 = vld1q_u8(p + r * 32 + 16);
                    const uint8x16_t w0 = vandq_u8(c0, m4), w1 = vandq_u8(c1, m4);
                    const uint8x16_t w2 = vshrq_n_u8(c0, 4), w3 = vshrq_n_u8(c1, 4);
                    int32x4_t ah = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(w0), h0);
                    uint32x4_t al = vdotq_u32(vdupq_n_u32(0), w0, l0);
                    ah = vdotq_s32(ah, vreinterpretq_s8_u8(w1), h1);
                    al = vdotq_u32(al, w1, l1);
                    ah = vdotq_s32(ah, vreinterpretq_s8_u8(w2), h2);
                    al = vdotq_u32(al, w2, l2);
                    ah = vdotq_s32(ah, vreinterpretq_s8_u8(w3), h3);
                    al = vdotq_u32(al, w3, l3);
                    t[r] = vaddq_s32(vshlq_n_s32(ah, 8), vreinterpretq_s32_u32(al));
                }
            } else {
                for (int r = 0; r < 4; r++) {
                    const uint8x16_t c0 = vld1q_u8(p + r * 32), c1 = vld1q_u8(p + r * 32 + 16);
                    int32x4_t ah = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(c0, m4)), h0);
                    ah = vdotq_s32(ah, vreinterpretq_s8_u8(vandq_u8(c1, m4)), h1);
                    ah = vdotq_s32(ah, vreinterpretq_s8_u8(vshrq_n_u8(c0, 4)), h2);
                    ah = vdotq_s32(ah, vreinterpretq_s8_u8(vshrq_n_u8(c1, 4)), h3);
                    t[r] = ah;
                }
            }
            const int32x4_t d = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
            const float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 128)));
            const float32x4_t wm = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 136)));
            yv = vfmaq_f32(yv, vcvtq_f32_s32(d), vmulq_n_f32(ws, as[g]));
            ym = vfmaq_n_f32(ym, wm, xs[g]);
        }
        float out[4];
        vst1q_f32(out, vaddq_f32(yv, ym));
        for (int r = 0; r < 4; r++) {
            const int64_t n = q * 4 + r;
            if (n < L.N) y[n] = out[r] + (L.bias ? L.bias[n] : 0.f);
        }
    }
}

// q8 (weight group 128 = two activation groups). USDOT for the low byte: needs i8mm.
TT_I8MM static void gemv_q8_neon_usdot(const Lin &L, const Act &a, float *y, int64_t q0, int64_t q1, int bits) {
    const int8_t *hi = a.hi.data();
    const uint8_t *lo = a.lo.data();
    const float *as = a.s.data(), *xs = a.xs.data();
    const int64_t G = L.G;
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 528;
        float32x4_t yv = vdupq_n_f32(0.f), ym = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 528) {
            const float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 512)));
            const float32x4_t wm = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 520)));
            for (int h = 0; h < 2; h++) {
                const int64_t ga = g * 2 + h;
                __builtin_prefetch(p + g_pf + h * 256);
                __builtin_prefetch(p + g_pf + h * 256 + 64);
                __builtin_prefetch(p + g_pf + h * 256 + 128);
                __builtin_prefetch(p + g_pf + h * 256 + 192);
                int32x4_t t[4];
                for (int r = 0; r < 4; r++) {
                    const int8_t *c = (const int8_t *)p + r * 128 + h * 64;
                    int32x4_t ah = vdupq_n_s32(0), al = vdupq_n_s32(0);
                    for (int j = 0; j < 4; j++) {
                        const int8x16_t w = vld1q_s8(c + 16 * j);
                        ah = vdotq_s32(ah, w, vld1q_s8(hi + ga * 64 + 16 * j));
                        if (bits == 16) al = vusdotq_s32(al, vld1q_u8(lo + ga * 64 + 16 * j), w);
                    }
                    t[r] = bits == 16 ? vaddq_s32(vshlq_n_s32(ah, 8), al) : ah;
                }
                const int32x4_t d = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
                yv = vfmaq_f32(yv, vcvtq_f32_s32(d), vmulq_n_f32(ws, as[ga]));
                ym = vfmaq_n_f32(ym, wm, xs[ga]);
            }
        }
        float out[4];
        vst1q_f32(out, vaddq_f32(yv, ym));
        for (int r = 0; r < 4; r++) {
            const int64_t n = q * 4 + r;
            if (n < L.N) y[n] = out[r] + (L.bias ? L.bias[n] : 0.f);
        }
    }
}


// q8, dotprod only. The low activation byte lo (0..255) is an unsigned operand, which only USDOT takes; here
// sum(lo * w) = sum((lo - 128) * w) + 128 * sum(w), with lo - 128 as a signed byte (lo ^ 0x80) for SDOT and
// sum(w) over the 64 codes of the group (Lin::wsum, made by pack()). Exact in integers: the result equals USDOT's.
static void gemv_q8_neon_sdot(const Lin &L, const Act &a, float *y, int64_t q0, int64_t q1, int bits) {
    const int8_t *hi = a.hi.data();
    const uint8_t *lo = a.lo.data();
    const float *as = a.s.data(), *xs = a.xs.data();
    const int64_t G = L.G;
    const uint8x16_t flip = vdupq_n_u8(0x80);
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 528;
        float32x4_t yv = vdupq_n_f32(0.f), ym = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 528) {
            const float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 512)));
            const float32x4_t wm = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 520)));
            for (int h = 0; h < 2; h++) {
                const int64_t ga = g * 2 + h;
                __builtin_prefetch(p + g_pf + h * 256);
                __builtin_prefetch(p + g_pf + h * 256 + 64);
                __builtin_prefetch(p + g_pf + h * 256 + 128);
                __builtin_prefetch(p + g_pf + h * 256 + 192);
                int32x4_t t[4];
                for (int r = 0; r < 4; r++) {
                    const int8_t *c = (const int8_t *)p + r * 128 + h * 64;
                    int32x4_t ah = vdupq_n_s32(0), al = vdupq_n_s32(0);
                    for (int j = 0; j < 4; j++) {
                        const int8x16_t w = vld1q_s8(c + 16 * j);
                        ah = vdotq_s32(ah, w, vld1q_s8(hi + ga * 64 + 16 * j));
                        if (bits == 16) al = vdotq_s32(al, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(lo + ga * 64 + 16 * j), flip)), w);
                    }
                    t[r] = bits == 16 ? vaddq_s32(vshlq_n_s32(ah, 8), al) : ah;
                }
                int32x4_t d = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
                if (bits == 16) d = vaddq_s32(d, vshlq_n_s32(vmovl_s16(vld1_s16(L.wsum + (q * 2 * G + ga) * 4)), 7));
                yv = vfmaq_f32(yv, vcvtq_f32_s32(d), vmulq_n_f32(ws, as[ga]));
                ym = vfmaq_n_f32(ym, wm, xs[ga]);
            }
        }
        float out[4];
        vst1q_f32(out, vaddq_f32(yv, ym));
        for (int r = 0; r < 4; r++) {
            const int64_t n = q * 4 + r;
            if (n < L.N) y[n] = out[r] + (L.bias ? L.bias[n] : 0.f);
        }
    }
}

// Several activation rows per pass (prompt processing): weights are unpacked once per group and reused.
static const int MB = 8;

static void gemv_q4_neon_m(const Lin &L, const Act *acts, int M, float *y, int64_t ystride, int64_t q0, int64_t q1) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int64_t G = L.G;
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 144;
        float32x4_t yv[MB], ym[MB];
        for (int m = 0; m < M; m++) yv[m] = ym[m] = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 144) {
            __builtin_prefetch(p + g_pf);
            __builtin_prefetch(p + g_pf + 64);
            __builtin_prefetch(p + g_pf + 128);
            uint8x16_t w[4][4];
            for (int r = 0; r < 4; r++) {
                const uint8x16_t c0 = vld1q_u8(p + r * 32), c1 = vld1q_u8(p + r * 32 + 16);
                w[r][0] = vandq_u8(c0, m4);
                w[r][1] = vandq_u8(c1, m4);
                w[r][2] = vshrq_n_u8(c0, 4);
                w[r][3] = vshrq_n_u8(c1, 4);
            }
            const float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 128)));
            const float32x4_t wm = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 136)));
            for (int m = 0; m < M; m++) {
                const int8_t *hi = acts[m].hi.data() + g * 64;
                const uint8_t *lo = acts[m].lo.data() + g * 64;
                int8x16_t h[4];
                uint8x16_t l[4];
                for (int i = 0; i < 4; i++) { h[i] = vld1q_s8(hi + 16 * i); l[i] = vld1q_u8(lo + 16 * i); }
                int32x4_t t[4];
                for (int r = 0; r < 4; r++) {
                    int32x4_t ah = vdupq_n_s32(0);
                    uint32x4_t al = vdupq_n_u32(0);
                    for (int i = 0; i < 4; i++) {
                        ah = vdotq_s32(ah, vreinterpretq_s8_u8(w[r][i]), h[i]);
                        al = vdotq_u32(al, w[r][i], l[i]);
                    }
                    t[r] = vaddq_s32(vshlq_n_s32(ah, 8), vreinterpretq_s32_u32(al));
                }
                const int32x4_t d = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
                yv[m] = vfmaq_f32(yv[m], vcvtq_f32_s32(d), vmulq_n_f32(ws, acts[m].s[g]));
                ym[m] = vfmaq_n_f32(ym[m], wm, acts[m].xs[g]);
            }
        }
        for (int m = 0; m < M; m++) {
            float out[4];
            vst1q_f32(out, vaddq_f32(yv[m], ym[m]));
            for (int r = 0; r < 4; r++) {
                const int64_t n = q * 4 + r;
                if (n < L.N) y[m * ystride + n] = out[r] + (L.bias ? L.bias[n] : 0.f);
            }
        }
    }
}

// USDOT variant (needs i8mm); gemv_q8_neon_m_sdot is the dotprod-only twin.
TT_I8MM static void gemv_q8_neon_m_usdot(const Lin &L, const Act *acts, int M, float *y, int64_t ystride, int64_t q0, int64_t q1) {
    const int64_t G = L.G;
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 528;
        float32x4_t yv[MB], ym[MB];
        for (int m = 0; m < M; m++) yv[m] = ym[m] = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 528) {
            const float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 512)));
            const float32x4_t wm = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 520)));
            for (int hh = 0; hh < 2; hh++) {
                const int64_t ga = g * 2 + hh;
                for (int i = 0; i < 4; i++) __builtin_prefetch(p + g_pf + hh * 256 + 64 * i);
                int8x16_t w[4][4];
                for (int r = 0; r < 4; r++)
                    for (int i = 0; i < 4; i++) w[r][i] = vld1q_s8((const int8_t *)p + r * 128 + hh * 64 + 16 * i);
                for (int m = 0; m < M; m++) {
                    const int8_t *hi = acts[m].hi.data() + ga * 64;
                    const uint8_t *lo = acts[m].lo.data() + ga * 64;
                    int32x4_t t[4];
                    for (int r = 0; r < 4; r++) {
                        int32x4_t ah = vdupq_n_s32(0), al = vdupq_n_s32(0);
                        for (int i = 0; i < 4; i++) {
                            ah = vdotq_s32(ah, w[r][i], vld1q_s8(hi + 16 * i));
                            al = vusdotq_s32(al, vld1q_u8(lo + 16 * i), w[r][i]);
                        }
                        t[r] = vaddq_s32(vshlq_n_s32(ah, 8), al);
                    }
                    const int32x4_t d = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
                    yv[m] = vfmaq_f32(yv[m], vcvtq_f32_s32(d), vmulq_n_f32(ws, acts[m].s[ga]));
                    ym[m] = vfmaq_n_f32(ym[m], wm, acts[m].xs[ga]);
                }
            }
        }
        for (int m = 0; m < M; m++) {
            float out[4];
            vst1q_f32(out, vaddq_f32(yv[m], ym[m]));
            for (int r = 0; r < 4; r++) {
                const int64_t n = q * 4 + r;
                if (n < L.N) y[m * ystride + n] = out[r] + (L.bias ? L.bias[n] : 0.f);
            }
        }
    }
}


static void gemv_q8_neon_m_sdot(const Lin &L, const Act *acts, int M, float *y, int64_t ystride, int64_t q0, int64_t q1) {
    const int64_t G = L.G;
    const uint8x16_t flip = vdupq_n_u8(0x80);
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 528;
        float32x4_t yv[MB], ym[MB];
        for (int m = 0; m < M; m++) yv[m] = ym[m] = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 528) {
            const float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 512)));
            const float32x4_t wm = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 520)));
            for (int hh = 0; hh < 2; hh++) {
                const int64_t ga = g * 2 + hh;
                for (int i = 0; i < 4; i++) __builtin_prefetch(p + g_pf + hh * 256 + 64 * i);
                int8x16_t w[4][4];
                for (int r = 0; r < 4; r++)
                    for (int i = 0; i < 4; i++) w[r][i] = vld1q_s8((const int8_t *)p + r * 128 + hh * 64 + 16 * i);
                const int32x4_t wc = vshlq_n_s32(vmovl_s16(vld1_s16(L.wsum + (q * 2 * G + ga) * 4)), 7);  // 128 * sum(w)
                for (int m = 0; m < M; m++) {
                    const int8_t *hi = acts[m].hi.data() + ga * 64;
                    const uint8_t *lo = acts[m].lo.data() + ga * 64;
                    int32x4_t t[4];
                    for (int r = 0; r < 4; r++) {
                        int32x4_t ah = vdupq_n_s32(0), al = vdupq_n_s32(0);
                        for (int i = 0; i < 4; i++) {
                            ah = vdotq_s32(ah, w[r][i], vld1q_s8(hi + 16 * i));
                            al = vdotq_s32(al, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(lo + 16 * i), flip)), w[r][i]);
                        }
                        t[r] = vaddq_s32(vshlq_n_s32(ah, 8), al);
                    }
                    int32x4_t d = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
                    d = vaddq_s32(d, wc);
                    yv[m] = vfmaq_f32(yv[m], vcvtq_f32_s32(d), vmulq_n_f32(ws, acts[m].s[ga]));
                    ym[m] = vfmaq_n_f32(ym[m], wm, acts[m].xs[ga]);
                }
            }
        }
        for (int m = 0; m < M; m++) {
            float out[4];
            vst1q_f32(out, vaddq_f32(yv[m], ym[m]));
            for (int r = 0; r < 4; r++) {
                const int64_t n = q * 4 + r;
                if (n < L.N) y[m * ystride + n] = out[r] + (L.bias ? L.bias[n] : 0.f);
            }
        }
    }
}

// Matrix-multiply kernels (i8mm): one USMMLA takes 8 inputs of two weight rows against the high and the low
// activation bytes: [r.hi, r.lo, (r+1).hi, (r+1).lo]. Half the dot-product instructions of the SDOT/UDOT kernels.
static inline int32x4_t mm_reduce(int32x4_t a01, int32x4_t a23) {
    static const int32_t sh[4] = {8, 0, 8, 0};  // [hi, lo] pairs: 256 * hi + lo
    const int32x4_t shv = vld1q_s32(sh);
    return vpaddq_s32(vshlq_s32(a01, shv), vshlq_s32(a23, shv));
}

TT_I8MM static void gemv_q4_mm(const Lin &L, const Act *acts, int M, float *y, int64_t ystride, int64_t q0, int64_t q1) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int64_t G = L.G;
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 144;
        float32x4_t yv[MB], ym[MB];
        for (int m = 0; m < M; m++) yv[m] = ym[m] = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 144) {
            if (g_pf) {
                __builtin_prefetch(p + g_pf);
                __builtin_prefetch(p + g_pf + 64);
                __builtin_prefetch(p + g_pf + 128);
            }
            uint8x16_t w01[8], w23[8];  // segments 0-3 (low nibbles), 4-7 (high nibbles)
            for (int c = 0; c < 4; c++) {
                const uint8x16_t x = vld1q_u8(p + c * 16), z = vld1q_u8(p + 64 + c * 16);
                w01[c] = vandq_u8(x, m4);
                w01[c + 4] = vshrq_n_u8(x, 4);
                w23[c] = vandq_u8(z, m4);
                w23[c + 4] = vshrq_n_u8(z, 4);
            }
            const float16x8_t sm = vld1q_f16((const float16_t *)(p + 128));  // scales[4], mins[4]
            const float32x4_t ws = vcvt_f32_f16(vget_low_f16(sm)), wm = vcvt_high_f32_f16(sm);
            for (int m = 0; m < M; m++) {
                const int8_t *b = acts[m].hl.data() + g * 128;
                int32x4_t a01 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
                for (int sgm = 0; sgm < 8; sgm++) {
                    const int8x16_t bv = vld1q_s8(b + 16 * sgm);
                    a01 = vusmmlaq_s32(a01, w01[sgm], bv);
                    a23 = vusmmlaq_s32(a23, w23[sgm], bv);
                }
                yv[m] = vfmaq_f32(yv[m], vcvtq_f32_s32(mm_reduce(a01, a23)), vmulq_n_f32(ws, acts[m].s[g]));
                ym[m] = vfmaq_n_f32(ym[m], wm, acts[m].xs[g]);
            }
        }
        for (int m = 0; m < M; m++) {
            float out[4];
            vst1q_f32(out, vaddq_f32(yv[m], ym[m]));
            for (int r = 0; r < 4; r++) {
                const int64_t n = q * 4 + r;
                if (n < L.N) y[m * ystride + n] = out[r] + (L.bias ? L.bias[n] : 0.f);
            }
        }
    }
}

TT_I8MM static void gemv_q8_mm(const Lin &L, const Act *acts, int M, float *y, int64_t ystride, int64_t q0, int64_t q1) {
    const int64_t G = L.G;
    for (int64_t q = q0; q < q1; q++) {
        const uint8_t *p = L.packed + q * G * 528;
        float32x4_t yv[MB], ym[MB];
        for (int m = 0; m < M; m++) yv[m] = ym[m] = vdupq_n_f32(0.f);
        for (int64_t g = 0; g < G; g++, p += 528) {
            const float32x4_t ws = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 512)));
            const float32x4_t wm = vcvt_f32_f16(vld1_f16((const float16_t *)(p + 520)));
            for (int hh = 0; hh < 2; hh++) {
                const int64_t ga = g * 2 + hh;
                const int8_t *w01 = (const int8_t *)p + hh * 128, *w23 = (const int8_t *)p + 256 + hh * 128;
                for (int i = 0; i < 4; i++) __builtin_prefetch(p + g_pf + hh * 256 + 64 * i);
                for (int m = 0; m < M; m++) {
                    const int8_t *b = acts[m].hl.data() + ga * 128;
                    int32x4_t a01 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
                    for (int sgm = 0; sgm < 8; sgm++) {
                        const int8x16_t bv = vld1q_s8(b + 16 * sgm);
                        a01 = vmmlaq_s32(a01, vld1q_s8(w01 + 16 * sgm), bv);
                        a23 = vmmlaq_s32(a23, vld1q_s8(w23 + 16 * sgm), bv);
                    }
                    yv[m] = vfmaq_f32(yv[m], vcvtq_f32_s32(mm_reduce(a01, a23)), vmulq_n_f32(ws, acts[m].s[ga]));
                    ym[m] = vfmaq_n_f32(ym[m], wm, acts[m].xs[ga]);
                }
            }
        }
        for (int m = 0; m < M; m++) {
            float out[4];
            vst1q_f32(out, vaddq_f32(yv[m], ym[m]));
            for (int r = 0; r < 4; r++) {
                const int64_t n = q * 4 + r;
                if (n < L.N) y[m * ystride + n] = out[r] + (L.bias ? L.bias[n] : 0.f);
            }
        }
    }
}

// exp for x <= 0 (Cephes polynomial); inputs below -87 flush towards 0.
static inline float32x4_t vexp_neg(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.f));
    const float32x4_t fx = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    x = vfmsq_n_f32(x, fx, 0.693359375f);
    x = vfmsq_n_f32(x, fx, -2.12194440e-4f);
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, x);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, x);
    y = vfmaq_f32(vaddq_f32(x, vdupq_n_f32(1.f)), y, vmulq_f32(x, x));
    const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(e));
}
#endif

#ifndef __aarch64__
// ---------------------------------------------------------------- x86 kernels (chosen at run time, see cpu_features)
// Linear layers: x86_gemv.inc, one body per instruction set (rows in vector lanes, int16 pairs, VPMADDWD / VPDPWSSD).
namespace x86_avx2 {
#define X_VR 8
#define X_VI __m256i
#define X_VF __m256
#define X_ATTR TT_AVX2
#define X_LOAD(p) _mm256_loadu_si256((const __m256i *)(const void *)(p))
#define X_AND _mm256_and_si256
#define X_SRLI16 _mm256_srli_epi16
#define X_SRAI16 _mm256_srai_epi16
#define X_SLLI16 _mm256_slli_epi16
#define X_SET1_EPI16 _mm256_set1_epi16
#define X_ZERO_I _mm256_setzero_si256
#define X_BCAST32(p) _mm256_set1_epi32(ld32(p))
#define X_DPWSSD(acc, a, b) _mm256_add_epi32(acc, _mm256_madd_epi16(a, b))
#define X_ZERO_F _mm256_setzero_ps
#define X_CVT _mm256_cvtepi32_ps
#define X_LOAD_HALF(p) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(p)))
#define X_SET1_F _mm256_set1_ps
#define X_MUL _mm256_mul_ps
#define X_ADD _mm256_add_ps
#define X_FMA _mm256_fmadd_ps
#define X_STORE_F _mm256_storeu_ps
#include "x86_gemv.inc"
#undef X_ATTR
#undef X_DPWSSD
}  // namespace x86_avx2
namespace x86_avxvnni {  // the AVX2 body with the fused VPDPWSSD (VEX encoding: Alder Lake and later, Zen 5)
#define X_ATTR TT_AVXVNNI
#define X_DPWSSD(acc, a, b) _mm256_dpwssd_avx_epi32(acc, a, b)
#include "x86_gemv.inc"
#undef X_VR
#undef X_VI
#undef X_VF
#undef X_ATTR
#undef X_LOAD
#undef X_AND
#undef X_SRLI16
#undef X_SRAI16
#undef X_SLLI16
#undef X_SET1_EPI16
#undef X_ZERO_I
#undef X_BCAST32
#undef X_DPWSSD
#undef X_ZERO_F
#undef X_CVT
#undef X_LOAD_HALF
#undef X_SET1_F
#undef X_MUL
#undef X_ADD
#undef X_FMA
#undef X_STORE_F
}  // namespace x86_avxvnni
namespace x86_avx512 {  // 16 rows per zmm (AVX512F + BW + VL + VNNI: Ice Lake, Sapphire Rapids, Zen 4)
#define X_VR 16
#define X_VI __m512i
#define X_VF __m512
#define X_ATTR TT_AVX512
#define X_LOAD(p) _mm512_loadu_si512((const void *)(p))
#define X_AND _mm512_and_si512
#define X_SRLI16 _mm512_srli_epi16
#define X_SRAI16 _mm512_srai_epi16
#define X_SLLI16 _mm512_slli_epi16
#define X_SET1_EPI16 _mm512_set1_epi16
#define X_ZERO_I _mm512_setzero_si512
#define X_BCAST32(p) _mm512_set1_epi32(ld32(p))
#define X_DPWSSD(acc, a, b) _mm512_dpwssd_epi32(acc, a, b)
#define X_ZERO_F _mm512_setzero_ps
#define X_CVT _mm512_cvtepi32_ps
#define X_LOAD_HALF(p) _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(const void *)(p)))
#define X_SET1_F _mm512_set1_ps
#define X_MUL _mm512_mul_ps
#define X_ADD _mm512_add_ps
#define X_FMA _mm512_fmadd_ps
#define X_STORE_F _mm512_storeu_ps
#include "x86_gemv.inc"
#undef X_VR
#undef X_VI
#undef X_VF
#undef X_ATTR
#undef X_LOAD
#undef X_AND
#undef X_SRLI16
#undef X_SRAI16
#undef X_SLLI16
#undef X_SET1_EPI16
#undef X_ZERO_I
#undef X_BCAST32
#undef X_DPWSSD
#undef X_ZERO_F
#undef X_CVT
#undef X_LOAD_HALF
#undef X_SET1_F
#undef X_MUL
#undef X_ADD
#undef X_FMA
#undef X_STORE_F
}  // namespace x86_avx512
#ifdef TT_X86_EMU512
// Test builds only (kernel_test_emu, -DTT_X86_EMU512): the AVX-512 body on a CPU without AVX-512, each 512-bit vector
// emulated by two AVX2 halves (lanes 0-7 / 8-15, the zmm's memory order), so the 16-row layout and code path run here.
namespace x86_emu512 {
struct VI { __m256i lo, hi; };
struct VF { __m256 lo, hi; };
TT_AVX2 static inline VI e_load(const void *p) { return {_mm256_loadu_si256((const __m256i *)p), _mm256_loadu_si256((const __m256i *)((const char *)p + 32))}; }
TT_AVX2 static inline VI e_and(VI a, VI b) { return {_mm256_and_si256(a.lo, b.lo), _mm256_and_si256(a.hi, b.hi)}; }
TT_AVX2 static inline VI e_srli16(VI a, int n) { return {_mm256_srli_epi16(a.lo, n), _mm256_srli_epi16(a.hi, n)}; }
TT_AVX2 static inline VI e_srai16(VI a, int n) { return {_mm256_srai_epi16(a.lo, n), _mm256_srai_epi16(a.hi, n)}; }
TT_AVX2 static inline VI e_slli16(VI a, int n) { return {_mm256_slli_epi16(a.lo, n), _mm256_slli_epi16(a.hi, n)}; }
TT_AVX2 static inline VI e_set1_epi16(short v) { return {_mm256_set1_epi16(v), _mm256_set1_epi16(v)}; }
TT_AVX2 static inline VI e_zero_i() { return {_mm256_setzero_si256(), _mm256_setzero_si256()}; }
TT_AVX2 static inline VI e_set1_epi32(int v) { return {_mm256_set1_epi32(v), _mm256_set1_epi32(v)}; }
TT_AVX2 static inline VI e_dpwssd(VI c, VI a, VI b) {
    return {_mm256_add_epi32(c.lo, _mm256_madd_epi16(a.lo, b.lo)), _mm256_add_epi32(c.hi, _mm256_madd_epi16(a.hi, b.hi))};
}
TT_AVX2 static inline VF e_zero_f() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; }
TT_AVX2 static inline VF e_cvt(VI a) { return {_mm256_cvtepi32_ps(a.lo), _mm256_cvtepi32_ps(a.hi)}; }
TT_AVX2 static inline VF e_load_half(const void *p) {
    return {_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p)), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)((const char *)p + 16)))};
}
TT_AVX2 static inline VF e_set1_f(float v) { return {_mm256_set1_ps(v), _mm256_set1_ps(v)}; }
TT_AVX2 static inline VF e_mul(VF a, VF b) { return {_mm256_mul_ps(a.lo, b.lo), _mm256_mul_ps(a.hi, b.hi)}; }
TT_AVX2 static inline VF e_add(VF a, VF b) { return {_mm256_add_ps(a.lo, b.lo), _mm256_add_ps(a.hi, b.hi)}; }
TT_AVX2 static inline VF e_fma(VF a, VF b, VF c) { return {_mm256_fmadd_ps(a.lo, b.lo, c.lo), _mm256_fmadd_ps(a.hi, b.hi, c.hi)}; }
TT_AVX2 static inline void e_store_f(float *p, VF v) { _mm256_storeu_ps(p, v.lo); _mm256_storeu_ps(p + 8, v.hi); }
#define X_VR 16
#define X_VI VI
#define X_VF VF
#define X_ATTR TT_AVX2
#define X_LOAD e_load
#define X_AND e_and
#define X_SRLI16 e_srli16
#define X_SRAI16 e_srai16
#define X_SLLI16 e_slli16
#define X_SET1_EPI16 e_set1_epi16
#define X_ZERO_I e_zero_i
#define X_BCAST32(p) e_set1_epi32(ld32(p))
#define X_DPWSSD e_dpwssd
#define X_ZERO_F e_zero_f
#define X_CVT e_cvt
#define X_LOAD_HALF e_load_half
#define X_SET1_F e_set1_f
#define X_MUL e_mul
#define X_ADD e_add
#define X_FMA e_fma
#define X_STORE_F e_store_f
#include "x86_gemv.inc"
#undef X_VR
#undef X_VI
#undef X_VF
#undef X_ATTR
#undef X_LOAD
#undef X_AND
#undef X_SRLI16
#undef X_SRAI16
#undef X_SLLI16
#undef X_SET1_EPI16
#undef X_ZERO_I
#undef X_BCAST32
#undef X_DPWSSD
#undef X_ZERO_F
#undef X_CVT
#undef X_LOAD_HALF
#undef X_SET1_F
#undef X_MUL
#undef X_ADD
#undef X_FMA
#undef X_STORE_F
}  // namespace x86_emu512
#endif

// x86 families: 1 AVX2 (baseline), 2 AVX-VNNI, 3 AVX512-VNNI; rows per block of each
enum { X86_NONE = 0, X86_AVX2 = 1, X86_AVXVNNI = 2, X86_AVX512 = 3 };
static int x86_rows(int isa) { return isa == X86_AVX512 ? 16 : 8; }
static const char *x86_name(int isa) {
    return isa == X86_AVX512 ? "avx512" : isa == X86_AVXVNNI ? "avxvnni" : isa == X86_AVX2 ? "avx2" : "scalar";
}
static bool g_x86_emu512 = false;  // set by cpu_features() in -DTT_X86_EMU512 builds on CPUs without AVX-512

// blocks b0..b1-1 of a pack_x86() layer for M activation rows
static void x86_gemv(int isa, const Lin &L, const Act *acts, int M, float *y, int64_t ystride, int64_t b0, int64_t b1) {
    if (isa == X86_AVX512) {
#ifdef TT_X86_EMU512
        if (g_x86_emu512) { x86_emu512::gemv(L, acts, M, y, ystride, b0, b1); return; }
#endif
        x86_avx512::gemv(L, acts, M, y, ystride, b0, b1);
    } else if (isa == X86_AVXVNNI) {
        x86_avxvnni::gemv(L, acts, M, y, ystride, b0, b1);
    } else {
        x86_avx2::gemv(L, acts, M, y, ystride, b0, b1);
    }
}

// quantize() of the scalar path, 8 inputs per instruction: the same codes, scales and sums bit for bit (the maximum is
// exact in any order, v * inv is one multiplication, VROUNDPS rounds to nearest even as nearbyint does, the sums are
// integers).
TT_AVX2 static void quantize_x86(const float *x, int64_t K, Act &a, int bits) {
    const float qmax = bits == 8 ? 127.f : 32767.f;
    const __m256 sign = _mm256_set1_ps(-0.f);
    const __m256i hi = _mm256_set1_epi32((int)qmax), lo = _mm256_set1_epi32(-(int)qmax);
    for (int64_t g = 0; g < K / AG; g++) {
        const float *v = x + g * AG;
        __m256 mx = _mm256_setzero_ps();
        for (int k = 0; k < AG; k += 8) mx = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(v + k)), mx);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        const float sc = amax / qmax, inv = amax > 0.f ? qmax / amax : 0.f;
        const __m256 iv = _mm256_set1_ps(inv);
        __m256i sum = _mm256_setzero_si256();
        for (int k = 0; k < AG; k += 16) {
            __m256i c0 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(v + k), iv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            __m256i c1 = _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(v + k + 8), iv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            c0 = _mm256_max_epi32(lo, _mm256_min_epi32(hi, c0));
            c1 = _mm256_max_epi32(lo, _mm256_min_epi32(hi, c1));
            sum = _mm256_add_epi32(sum, _mm256_add_epi32(c0, c1));
            _mm256_storeu_si256((__m256i *)(a.q.data() + g * AG + k), _mm256_permute4x64_epi64(_mm256_packs_epi32(c0, c1), 0xD8));
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        a.s[g] = sc;
        a.xs[g] = sc * (float)(int64_t)_mm_cvtsi128_si32(s4);
    }
}

// Attention of one KV head (attend_head's arithmetic, bit for bit): scores 8 keys per vector, each lane the scalar
// path's sum of rounded products in dimension order (mul then add: the desktop build does not fuse them there; the
// empty asm keeps the compiler from fusing them here), softmax numerators and their sum by the scalar code (expf), the
// values 64 dimensions per pass with one FMA per row and dimension in row order, then / sum.
TT_AVX2 static inline __m256 tt_keep(__m256 v) { __asm__("" : "+x"(v)); return v; }
TT_AVX2 static inline __m128 tt_keep(__m128 v) { __asm__("" : "+x"(v)); return v; }

// columns t = 0..7 of the 8 x 8 block rows[r][i0 + t]
TT_AVX2 static inline void transpose8(const float *const *rows, int i0, __m256 *c) {
    const __m256 r0 = _mm256_loadu_ps(rows[0] + i0), r1 = _mm256_loadu_ps(rows[1] + i0), r2 = _mm256_loadu_ps(rows[2] + i0);
    const __m256 r3 = _mm256_loadu_ps(rows[3] + i0), r4 = _mm256_loadu_ps(rows[4] + i0), r5 = _mm256_loadu_ps(rows[5] + i0);
    const __m256 r6 = _mm256_loadu_ps(rows[6] + i0), r7 = _mm256_loadu_ps(rows[7] + i0);
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1), t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3), t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    c[0] = _mm256_permute2f128_ps(u0, u4, 0x20); c[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    c[2] = _mm256_permute2f128_ps(u2, u6, 0x20); c[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    c[4] = _mm256_permute2f128_ps(u0, u4, 0x31); c[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    c[6] = _mm256_permute2f128_ps(u2, u6, 0x31); c[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

// raw scores (before * fs) of keys j..j+7 for nr (1 or 2) query heads
TT_AVX2 static inline void scores8(const float *K, int64_t j, const float *q0, const float *q1, int nr, __m256 &a0, __m256 &a1) {
    const float *rows[8];
    for (int r = 0; r < 8; r++) rows[r] = K + (j + r) * HD;
    for (int i = 0; i < HD; i += 8) {
        __m256 c[8];
        transpose8(rows, i, c);
        for (int t = 0; t < 8; t++) {
            a0 = _mm256_add_ps(a0, tt_keep(_mm256_mul_ps(c[t], _mm256_broadcast_ss(q0 + i + t))));
            if (nr > 1) a1 = _mm256_add_ps(a1, tt_keep(_mm256_mul_ps(c[t], _mm256_broadcast_ss(q1 + i + t))));
        }
    }
}

// The cache rows come from DRAM (the weights evict them between layers) and the transposed reads of attend_head_x86
// are no stream for the hardware prefetcher: it reads the next block's keys and this block's values in row order first
// (measured: 5.6 against 6.9 ms for all heads of a step at 210 rows, one core of the VM).
TT_AVX2 static inline void touch_rows(const float *base, int64_t j0, int64_t j1) {
    __m256 t = _mm256_setzero_ps();
    for (int64_t r = j0; r < j1; r++)
        for (int c = 0; c < HD; c += 16) t = _mm256_or_ps(t, _mm256_loadu_ps(base + r * HD + c));
    __asm__ volatile("" ::"x"(t));
}

TT_AVX2 static void attend_head_x86(const float *q, const float *K, const float *V, int rep, int64_t L, float fs,
                                    float *out, float *sbuf, float vskip = 0.f) {
    const __m256 fsv = _mm256_set1_ps(fs);
    for (int r0 = 0; r0 < rep; r0 += 2) {
        const int nr = std::min(2, rep - r0);
        const float *q0 = q + r0 * HD, *q1 = q + (r0 + nr - 1) * HD;
        float *s0 = sbuf + r0 * (L + 8), *s1 = sbuf + (r0 + nr - 1) * (L + 8);
        int64_t j = 0;
        if (r0 == 0) touch_rows(K, 0, std::min<int64_t>(L, 16));
        for (; j + 16 <= L; j += 16) {  // two blocks of 8 keys: four independent sums in flight
            if (r0 == 0) {
                touch_rows(K, j + 16, std::min<int64_t>(L, j + 32));
                touch_rows(V, j, j + 16);
            }
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            scores8(K, j, q0, q1, nr, a0, a1);
            scores8(K, j + 8, q0, q1, nr, b0, b1);
            _mm256_storeu_ps(s0 + j, _mm256_mul_ps(a0, fsv));
            _mm256_storeu_ps(s0 + j + 8, _mm256_mul_ps(b0, fsv));
            if (nr > 1) { _mm256_storeu_ps(s1 + j, _mm256_mul_ps(a1, fsv)); _mm256_storeu_ps(s1 + j + 8, _mm256_mul_ps(b1, fsv)); }
        }
        for (; j + 8 <= L; j += 8) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            scores8(K, j, q0, q1, nr, a0, a1);
            _mm256_storeu_ps(s0 + j, _mm256_mul_ps(a0, fsv));
            if (nr > 1) _mm256_storeu_ps(s1 + j, _mm256_mul_ps(a1, fsv));
        }
        for (; j < L; j++)
            for (int r = 0; r < nr; r++) {
                const float *k = K + j * HD, *qr = q + (r0 + r) * HD;
                __m128 a = _mm_setzero_ps();
                for (int i = 0; i < HD; i++) a = _mm_add_ss(a, tt_keep(_mm_mul_ss(_mm_load_ss(k + i), _mm_load_ss(qr + i))));
                (r ? s1 : s0)[j] = _mm_cvtss_f32(_mm_mul_ss(a, _mm_set_ss(fs)));
            }
    }
    for (int r = 0; r < rep; r++) {
        float *s = sbuf + r * (L + 8);
        float mx = -INFINITY;
        for (int64_t j = 0; j < L; j++) mx = std::max(mx, s[j]);
        float sum = 0.f;
        for (int64_t j = 0; j < L; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
        float *o = out + r * HD;
        const __m256 sv = _mm256_set1_ps(sum);
        for (int half = 0; half < 2; half++) {
            __m256 acc[8];
            for (int u = 0; u < 8; u++) acc[u] = _mm256_setzero_ps();
            for (int64_t j = 0; j < L; j++) {
                if (s[j] < vskip) continue;
                const __m256 p = _mm256_set1_ps(s[j]);
                const float *v = V + j * HD + half * 64;
                for (int u = 0; u < 8; u++) acc[u] = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8 * u), acc[u]);
            }
            for (int u = 0; u < 8; u++) _mm256_storeu_ps(o + half * 64 + 8 * u, _mm256_div_ps(acc[u], sv));
        }
    }
}
#endif

// a[i] = silu(a[i]) * a[I + i]
static void silu_mul(float *a, int64_t i0, int64_t i1, int64_t I) {
    int64_t i = i0;
#ifdef __aarch64__
    for (; i + 4 <= i1; i += 4) {
        const float32x4_t g = vld1q_f32(a + i);
        const float32x4_t e = vexp_neg(vnegq_f32(vabsq_f32(g)));  // exp(-|g|)
        const float32x4_t den = vaddq_f32(e, vdupq_n_f32(1.f));
        const float32x4_t sig = vdivq_f32(vbslq_f32(vcgezq_f32(g), vdupq_n_f32(1.f), e), den);
        vst1q_f32(a + i, vmulq_f32(vmulq_f32(g, sig), vld1q_f32(a + I + i)));
    }
#endif
    for (; i < i1; i++) a[i] = a[i] / (1.f + std::exp(-a[i])) * a[I + i];
}

static inline void rmsnorm(const float *x, const float *w, int64_t n, float eps, float *out) {
    float ss = 0.f;
#ifdef __aarch64__
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
    for (int64_t i = 0; i < n; i += 8) {  // n is a multiple of 8 here
        const float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        a0 = vfmaq_f32(a0, v0, v0);
        a1 = vfmaq_f32(a1, v1, v1);
    }
    ss = vaddvq_f32(vaddq_f32(a0, a1));
#else
    for (int64_t i = 0; i < n; i++) ss += x[i] * x[i];
#endif
    const float r = 1.f / std::sqrt(ss / (float)n + eps);
    for (int64_t i = 0; i < n; i++) out[i] = x[i] * r * w[i];
}

static inline void rope(float *v, const float *cs, const float *sn) {
    for (int i = 0; i < HD / 2; i++) {
        const float a = v[i], b = v[i + HD / 2];
        v[i] = a * cs[i] - b * sn[i];
        v[i + HD / 2] = b * cs[i] + a * sn[i];
    }
}

// One KV head: rep query heads (q, rep * HD) against K, V rows 0..L-1 (fp16 on aarch64); out rep * HD.
static void attend_head(const float *q, const kv_t *K, const kv_t *V, int rep, int64_t L, float fs, float *out,
                        float *sbuf, float vskip = 0.f) {
    for (int r = 0; r < rep; r++) {
        const float *qr = q + r * HD;
        float *s = sbuf + r * (L + 8);
        float mx = -INFINITY;
#ifdef __aarch64__
        float32x4_t qv[HD / 4];
        for (int i = 0; i < HD / 4; i++) qv[i] = vld1q_f32(qr + 4 * i);
        for (int64_t j = 0; j < L; j++) {
            const float16_t *k = (const float16_t *)(K + j * HD);
            float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
            for (int i = 0; i < HD / 16; i++) {
                const float16x8_t k0 = vld1q_f16(k + 16 * i), k1 = vld1q_f16(k + 16 * i + 8);
                a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(k0)), qv[4 * i]);
                a1 = vfmaq_f32(a1, vcvt_high_f32_f16(k0), qv[4 * i + 1]);
                a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(k1)), qv[4 * i + 2]);
                a3 = vfmaq_f32(a3, vcvt_high_f32_f16(k1), qv[4 * i + 3]);
            }
            s[j] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * fs;
            mx = std::max(mx, s[j]);
        }
        float sum = 0.f;
        int64_t j = 0;
        float32x4_t vs = vdupq_n_f32(0.f);
        for (; j + 4 <= L; j += 4) {
            const float32x4_t e = vexp_neg(vsubq_f32(vld1q_f32(s + j), vdupq_n_f32(mx)));
            vst1q_f32(s + j, e);
            vs = vaddq_f32(vs, e);
        }
        sum = vaddvq_f32(vs);
        for (; j < L; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
        const float inv = 1.f / sum;
        float *o = out + r * HD;
        for (int part = 0; part < 4; part++) {  // 32 dims per pass: accumulators stay in registers
            float32x4_t acc[8];
            for (int i = 0; i < 8; i++) acc[i] = vdupq_n_f32(0.f);
            for (int64_t jj = 0; jj < L; jj++) {
                const float16_t *v = (const float16_t *)(V + jj * HD) + part * 32;
                const float32x4_t pw = vdupq_n_f32(s[jj]);
                for (int i = 0; i < 4; i++) {
                    const float16x8_t v8 = vld1q_f16(v + 8 * i);
                    acc[2 * i] = vfmaq_f32(acc[2 * i], pw, vcvt_f32_f16(vget_low_f16(v8)));
                    acc[2 * i + 1] = vfmaq_f32(acc[2 * i + 1], pw, vcvt_high_f32_f16(v8));
                }
            }
            for (int i = 0; i < 8; i++) vst1q_f32(o + part * 32 + 4 * i, vmulq_n_f32(acc[i], inv));
        }
#else
        for (int64_t j = 0; j < L; j++) {
            const kv_t *k = K + j * HD;
            float a = 0.f;
            for (int i = 0; i < HD; i++) a += (float)k[i] * qr[i];
            s[j] = a * fs;
            mx = std::max(mx, s[j]);
        }
        float sum = 0.f;
        for (int64_t j = 0; j < L; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
        float *o = out + r * HD;
        for (int i = 0; i < HD; i++) o[i] = 0.f;
        for (int64_t j = 0; j < L; j++) {
            if (s[j] < vskip) continue;
            const kv_t *v = V + j * HD;
            for (int i = 0; i < HD; i++) o[i] += s[j] * (float)v[i];
        }
        for (int i = 0; i < HD; i++) o[i] /= sum;
#endif
    }
}

#ifdef __aarch64__
static const int64_t BR = 128;  // rows per attention task (32 KiB of V: stays in L1 across the passes)
static int g_apf = 0;           // attention: prefetch K / V rows this many rows ahead (0: off)

static inline void prefetch_row(const kv_t *row) {
    const char *p = (const char *)row;
    __builtin_prefetch(p);
    __builtin_prefetch(p + 64);
    __builtin_prefetch(p + 128);
    __builtin_prefetch(p + 192);
}

// Raw scores of rows j0..j1-1 of one KV head for its rep (<= 2) query heads; each K row is read once.
static void attn_scores(const float *q, const kv_t *K, int rep, int64_t j0, int64_t j1, float fs, float *s,
                        int64_t stride) {
    for (int64_t j = j0; j < j1; j++) {
        const float16_t *k = (const float16_t *)(K + j * HD);
        if (g_apf) prefetch_row(K + (j + g_apf) * HD);
        float32x4_t a[2][4];
        for (int r = 0; r < 2; r++)
            for (int i = 0; i < 4; i++) a[r][i] = vdupq_n_f32(0.f);
        for (int i = 0; i < HD / 16; i++) {
            const float16x8_t k0 = vld1q_f16(k + 16 * i), k1 = vld1q_f16(k + 16 * i + 8);
            const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(k0)), f1 = vcvt_high_f32_f16(k0);
            const float32x4_t f2 = vcvt_f32_f16(vget_low_f16(k1)), f3 = vcvt_high_f32_f16(k1);
            for (int r = 0; r < rep; r++) {
                const float *qr = q + r * HD + 16 * i;
                a[r][0] = vfmaq_f32(a[r][0], f0, vld1q_f32(qr));
                a[r][1] = vfmaq_f32(a[r][1], f1, vld1q_f32(qr + 4));
                a[r][2] = vfmaq_f32(a[r][2], f2, vld1q_f32(qr + 8));
                a[r][3] = vfmaq_f32(a[r][3], f3, vld1q_f32(qr + 12));
            }
        }
        for (int r = 0; r < rep; r++)
            s[r * stride + j] = vaddvq_f32(vaddq_f32(vaddq_f32(a[r][0], a[r][1]), vaddq_f32(a[r][2], a[r][3]))) * fs;
    }
}

// Scores with FMLAL: keys and query stay fp16, products accumulate exactly in fp32. q16 [rep][HD] is the query
// rounded to fp16 (the keys are fp16 already). One query head per pass; the block's keys stay in L1.
TT_FHM static void attn_scores_fml(const float16_t *q16, const kv_t *K, int rep, int64_t j0, int64_t j1, float fs, float *s,
                            int64_t stride) {
    for (int r = 0; r < rep; r++) {
        float16x8_t qv[HD / 8];
        for (int i = 0; i < HD / 8; i++) qv[i] = vld1q_f16(q16 + r * HD + 8 * i);
        float *sr = s + r * stride;
        for (int64_t j = j0; j < j1; j++) {
            const float16_t *k = (const float16_t *)(K + j * HD);
            float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f), a3 = vdupq_n_f32(0.f);
            for (int i = 0; i < HD / 8; i += 2) {
                const float16x8_t k0 = vld1q_f16(k + 8 * i), k1 = vld1q_f16(k + 8 * i + 8);
                a0 = vfmlalq_low_f16(a0, k0, qv[i]);
                a1 = vfmlalq_high_f16(a1, k0, qv[i]);
                a2 = vfmlalq_low_f16(a2, k1, qv[i + 1]);
                a3 = vfmlalq_high_f16(a3, k1, qv[i + 1]);
            }
            sr[j] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * fs;
        }
    }
}

// part[r][HD] = sum over rows j0..j1-1 of p[r][j] * V[j] (p: softmax numerators, the largest is 1).
// Rows where every query head's numerator is below thr are not read (thr 0: all rows). Returns rows read.
static int64_t attn_values(const float *p, const kv_t *V, int rep, int64_t j0, int64_t j1, int64_t stride,
                           float *part, float thr) {
    int32_t idx[BR];
    int n = 0;
    for (int64_t j = j0; j < j1; j++)
        if (p[j] >= thr || (rep > 1 && p[stride + j] >= thr)) idx[n++] = (int32_t)j;
    for (int pt = 0; pt < 4; pt++) {  // 32 dims per pass: accumulators of both query heads stay in registers
        float32x4_t acc[2][8];
        for (int r = 0; r < 2; r++)
            for (int i = 0; i < 8; i++) acc[r][i] = vdupq_n_f32(0.f);
        for (int k = 0; k < n; k++) {
            const int64_t j = idx[k];
            if (g_apf && pt == 0) prefetch_row(V + (j + g_apf) * HD);
            const float16_t *v = (const float16_t *)(V + j * HD) + pt * 32;
            float32x4_t f[8];
            for (int i = 0; i < 4; i++) {
                const float16x8_t v8 = vld1q_f16(v + 8 * i);
                f[2 * i] = vcvt_f32_f16(vget_low_f16(v8));
                f[2 * i + 1] = vcvt_high_f32_f16(v8);
            }
            for (int r = 0; r < rep; r++) {
                const float32x4_t pw = vdupq_n_f32(p[r * stride + j]);
                for (int i = 0; i < 8; i++) acc[r][i] = vfmaq_f32(acc[r][i], pw, f[i]);
            }
        }
        for (int r = 0; r < rep; r++)
            for (int i = 0; i < 8; i++) vst1q_f32(part + r * HD + pt * 32 + 4 * i, acc[r][i]);
    }
    return n;
}

// Coarse scores of rows j0..j1-1 from the int8 keys (per-row scale ks) and int8 queries q8 [rep][HD]:
// s[r][j] = qf[r] * ks[j] * dot. The exact score lies within cb[r] * ks[j] of it; lb/ub [rep] get the block's
// largest lower and upper bound.
static void attn_coarse(const int8_t *q8, const float *qf, const float *cb, const int8_t *K8, const float *ks, int rep,
                        int64_t j0, int64_t j1, float *s, int64_t stride, float *lb, float *ub) {
    int8x16_t qv[2][8];
    for (int r = 0; r < 2; r++)
        for (int i = 0; i < 8; i++) qv[r][i] = vld1q_s8(q8 + (r < rep ? r : 0) * HD + 16 * i);
    float lbm[2] = {-INFINITY, -INFINITY}, ubm[2] = {-INFINITY, -INFINITY};
    for (int64_t j = j0; j < j1; j++) {
        const int8_t *k = K8 + j * HD;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        for (int i = 0; i < 8; i++) {
            const int8x16_t kv = vld1q_s8(k + 16 * i);
            a0 = vdotq_s32(a0, kv, qv[0][i]);
            a1 = vdotq_s32(a1, kv, qv[1][i]);
        }
        const float kj = ks[j];
        const int32_t d[2] = {vaddvq_s32(a0), vaddvq_s32(a1)};
        for (int r = 0; r < rep; r++) {
            const float sc = (float)d[r] * (qf[r] * kj), mg = cb[r] * kj;
            s[r * stride + j] = sc;
            lbm[r] = std::max(lbm[r], sc - mg);
            ubm[r] = std::max(ubm[r], sc + mg);
        }
    }
    for (int r = 0; r < rep; r++) { lb[r] = lbm[r]; ub[r] = ubm[r]; }
}

// Exact pass over the rows of j0..j1-1 whose score bound reaches thr[r] for some query head: scores from the fp16
// keys, e = exp(score - m0[r]) (m0: an upper bound of the largest score), part[r] += e * V[j], sum[r] += e.
// Returns the rows read.
static int64_t attn_fine(const float *q, const kv_t *K, const kv_t *V, const float *ks, const float *cs,
                         const float *cb, const float *thr, const float *m0, int rep, int64_t j0, int64_t j1,
                         int64_t stride, float fs, float *part, float *sum) {
    int32_t idx[BR];
    float e[2][BR + 4];
    int n = 0;
    for (int64_t j = j0; j < j1; j++) {
        const float kj = ks[j];
        if (cs[j] + cb[0] * kj >= thr[0] || (rep > 1 && cs[stride + j] + cb[1] * kj >= thr[1])) idx[n++] = (int32_t)j;
    }
    for (int k = 0; k < n; k++) {
        const float16_t *kr = (const float16_t *)(K + (int64_t)idx[k] * HD);
        float32x4_t a[2][4];
        for (int r = 0; r < 2; r++)
            for (int i = 0; i < 4; i++) a[r][i] = vdupq_n_f32(0.f);
        for (int i = 0; i < HD / 16; i++) {
            const float16x8_t k0 = vld1q_f16(kr + 16 * i), k1 = vld1q_f16(kr + 16 * i + 8);
            const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(k0)), f1 = vcvt_high_f32_f16(k0);
            const float32x4_t f2 = vcvt_f32_f16(vget_low_f16(k1)), f3 = vcvt_high_f32_f16(k1);
            for (int r = 0; r < rep; r++) {
                const float *qr = q + r * HD + 16 * i;
                a[r][0] = vfmaq_f32(a[r][0], f0, vld1q_f32(qr));
                a[r][1] = vfmaq_f32(a[r][1], f1, vld1q_f32(qr + 4));
                a[r][2] = vfmaq_f32(a[r][2], f2, vld1q_f32(qr + 8));
                a[r][3] = vfmaq_f32(a[r][3], f3, vld1q_f32(qr + 12));
            }
        }
        for (int r = 0; r < rep; r++)
            e[r][k] = vaddvq_f32(vaddq_f32(vaddq_f32(a[r][0], a[r][1]), vaddq_f32(a[r][2], a[r][3]))) * fs - m0[r];
    }
    for (int r = 0; r < rep; r++) {
        float32x4_t vs = vdupq_n_f32(0.f);
        for (int k = n; k < ((n + 3) & ~3); k++) e[r][k] = -200.f;  // padding: exp -> 0
        for (int k = 0; k < n; k += 4) {
            const float32x4_t x = vexp_neg(vminq_f32(vld1q_f32(e[r] + k), vdupq_n_f32(0.f)));
            vst1q_f32(e[r] + k, x);
            vs = vaddq_f32(vs, x);
        }
        sum[r] = vaddvq_f32(vs);
    }
    for (int pt = 0; pt < 4; pt++) {
        float32x4_t acc[2][8];
        for (int r = 0; r < 2; r++)
            for (int i = 0; i < 8; i++) acc[r][i] = vdupq_n_f32(0.f);
        for (int k = 0; k < n; k++) {
            const float16_t *v = (const float16_t *)(V + (int64_t)idx[k] * HD) + pt * 32;
            float32x4_t f[8];
            for (int i = 0; i < 4; i++) {
                const float16x8_t v8 = vld1q_f16(v + 8 * i);
                f[2 * i] = vcvt_f32_f16(vget_low_f16(v8));
                f[2 * i + 1] = vcvt_high_f32_f16(v8);
            }
            for (int r = 0; r < rep; r++) {
                const float32x4_t pw = vdupq_n_f32(e[r][k]);
                for (int i = 0; i < 8; i++) acc[r][i] = vfmaq_f32(acc[r][i], pw, f[i]);
            }
        }
        for (int r = 0; r < rep; r++)
            for (int i = 0; i < 8; i++) vst1q_f32(part + r * HD + pt * 32 + 4 * i, acc[r][i]);
    }
    return n;
}

// Transposed int8 value cache of one KV head: [column group 8][segment S/8][column pair 8][2 columns][8 rows],
// values v8 = round(v / vs[row]). One SMMLA takes 8 rows of two columns against the high and low bytes of the
// 16-bit row weights.

// part[r][HD] = sum over rows j0..j1-1 (j0 a multiple of 8) of e[r][j] * v[j], from the int8 values:
// weights w = e * vs are quantized to 16 bits per block (step = block maximum / 32639).
TT_I8MM static void attn_values8(const float *e, const int8_t *V8, const float *vs, int rep, int64_t j0, int64_t j1,
                         int64_t stride, int64_t S, float *part) {
    const int n = (int)(j1 - j0), nseg = (n + 7) / 8;
    alignas(16) int8_t wb[2][(BR / 8) * 16];
    float delta[2] = {0.f, 0.f};
    memset(wb, 0, sizeof(wb));
    for (int r = 0; r < rep; r++) {
        float w[BR + 8];
        float wmax = 0.f;
        int k = 0;
        float32x4_t vm = vdupq_n_f32(0.f);
        for (; k + 4 <= n; k += 4) {
            const float32x4_t wv = vmulq_f32(vld1q_f32(e + r * stride + j0 + k), vld1q_f32(vs + j0 + k));
            vst1q_f32(w + k, wv);
            vm = vmaxq_f32(vm, wv);
        }
        wmax = vmaxvq_f32(vm);
        for (; k < n; k++) { w[k] = e[r * stride + j0 + k] * vs[j0 + k]; wmax = std::max(wmax, w[k]); }
        for (k = n; k < nseg * 8; k++) w[k] = 0.f;
        const float inv = wmax > 0.f ? 32639.f / wmax : 0.f;
        delta[r] = wmax / 32639.f;
        for (int k = 0; k < nseg * 8; k += 8) {
            const int32x4_t c0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(w + k), inv));
            const int32x4_t c1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(w + k + 4), inv));
            const int16x8_t c = vcombine_s16(vqmovn_s32(c0), vqmovn_s32(c1));
            vst1_s8(wb[r] + (k / 8) * 16, vrshrn_n_s16(c, 8));
            vst1_s8(wb[r] + (k / 8) * 16 + 8, vmovn_s16(c));
        }
    }
    for (int pg = 0; pg < 8; pg++) {
        int32x4_t acc[2][8];
        for (int r = 0; r < 2; r++)
            for (int i = 0; i < 8; i++) acc[r][i] = vdupq_n_s32(0);
        const int8_t *vp = V8 + ((size_t)pg * (S / 8) + j0 / 8) * 128;
        for (int sg = 0; sg < nseg; sg++, vp += 128) {
            const int8x16_t b0 = vld1q_s8(wb[0] + sg * 16), b1 = vld1q_s8(wb[1] + sg * 16);
            for (int pr = 0; pr < 8; pr++) {
                const int8x16_t a = vld1q_s8(vp + pr * 16);
                acc[0][pr] = vmmlaq_s32(acc[0][pr], a, b0);
                acc[1][pr] = vmmlaq_s32(acc[1][pr], a, b1);
            }
        }
        for (int r = 0; r < rep; r++)
            for (int pr = 0; pr < 8; pr += 2)
                vst1q_f32(part + r * HD + pg * 16 + pr * 2,
                          vmulq_n_f32(vcvtq_f32_s32(mm_reduce(acc[r][pr], acc[r][pr + 1])), delta[r]));
    }
}

// In place: s -> exp(s - max); returns the sum.
static float softmax_num(float *s, int64_t L) {
    float mx = -INFINITY;
    int64_t i = 0;
    float32x4_t vm = vdupq_n_f32(-INFINITY);
    for (; i + 4 <= L; i += 4) vm = vmaxq_f32(vm, vld1q_f32(s + i));
    mx = vmaxvq_f32(vm);
    for (; i < L; i++) mx = std::max(mx, s[i]);
    float32x4_t vs = vdupq_n_f32(0.f);
    int64_t j = 0;
    for (; j + 4 <= L; j += 4) {
        const float32x4_t e = vexp_neg(vsubq_f32(vld1q_f32(s + j), vdupq_n_f32(mx)));
        vst1q_f32(s + j, e);
        vs = vaddq_f32(vs, e);
    }
    float sum = vaddvq_f32(vs);
    for (; j < L; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
    return sum;
}
#endif

// ---------------------------------------------------------------- CPU features and kernel choice
struct CpuFeatures {
    bool dotprod = false, fp16 = false, i8mm = false, fhm = false;  // aarch64
    bool avx2 = false;     // x86: AVX2 + FMA + F16C, ymm state enabled by the OS
    bool avxvnni = false;  // + AVX-VNNI (VEX VPDPWSSD)
    bool avx512 = false;   // + AVX512 F, BW, VL, VNNI, zmm state enabled by the OS
    int best_x86() const { return avx512 ? 3 : avxvnni ? 2 : avx2 ? 1 : 0; }
};

// Read once from the kernel's hardware capability bits (the same on Android and Linux); x86: CPUID and XGETBV.
static const CpuFeatures &cpu_features() {
    static const CpuFeatures c = [] {
        CpuFeatures f;
#ifdef __aarch64__
        const unsigned long h1 = getauxval(AT_HWCAP), h2 = getauxval(AT_HWCAP2);
        f.dotprod = (h1 & HWCAP_ASIMDDP) != 0;
        f.fp16 = (h1 & HWCAP_ASIMDHP) != 0;
        f.fhm = (h1 & HWCAP_ASIMDFHM) != 0;
        f.i8mm = (h2 & HWCAP2_I8MM) != 0;
#elif defined(__x86_64__) || defined(__i386__)
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (__get_cpuid(1, &a, &b, &c, &d)) {
            const bool osxsave = c & (1u << 27), avx = c & (1u << 28), fma = c & (1u << 12), f16c = c & (1u << 29);
            uint64_t xcr0 = 0;
            if (osxsave) {
                uint32_t lo, hi;
                __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
                xcr0 = ((uint64_t)hi << 32) | lo;
            }
            const bool ymm = (xcr0 & 0x6) == 0x6, zmm = (xcr0 & 0xe6) == 0xe6;
            if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
                f.avx2 = avx && fma && f16c && ymm && (b & (1u << 5));
                f.avx512 = f.avx2 && zmm && (b & (1u << 16)) && (b & (1u << 30)) && (b & (1u << 31)) && (c & (1u << 11));
            }
            if (__get_cpuid_count(7, 1, &a, &b, &c, &d)) f.avxvnni = f.avx2 && (a & (1u << 4));
        }
#ifdef TT_X86_EMU512
        if (f.avx2 && !f.avx512) { f.avx512 = true; g_x86_emu512 = true; }  // test build: emulated (two AVX2 halves)
#endif
#endif
        return f;
    }();
    return c;
}

// ---------------------------------------------------------------- model
struct Options {
    int act_bits = 16;
    bool neon = true, mm = false;
    bool usdot = false;   // q8 NEON kernels take the low activation byte with USDOT (i8mm); else SDOT + code sums
    int64_t chunk = 16;
    int kv_sim8 = 0;
    float vskip = 0.f;  // V rows with softmax numerator below this are skipped
    bool v8 = false;      // attention values from the transposed int8 cache (SMMLA)
    bool fml = false;     // attention scores with FMLAL (query rounded to fp16)
    bool act_stats = false;
    int64_t head2 = 0;        // two-stage head: exact logits only for this many best rows of a coarse pass (0: off)
    bool head2_check = false, head2_build = false, head2_mask = false;
    bool keep_v16 = false;    // also write fp16 value rows when the int8 value cache is on (path sweeps)
    float mlp_drop = 0.f;
    bool coarse = false;  // attention: int8 key pass first, exact rows only where the bound allows weight >= vskip
    int xisa = 0;         // x86: the SIMD family of the linear layers when neon (= "SIMD kernels on") is set: X86_AVX2 ..
};

// The defaults for this CPU: every path the CPU has (Pixel 8: mm + USDOT + v8 + fml; Pixel 7 Pro: neon with
// SDOT/UDOT, fp32 scores, fp16 values). Call before reading the command line.
static void cpu_defaults(Options &o, const CpuFeatures &c = cpu_features()) {
#ifdef __aarch64__
    o.neon = c.dotprod;
    o.mm = c.i8mm;
    o.usdot = c.i8mm;
    o.v8 = c.i8mm;
    o.fml = c.fhm;
#else
    o.neon = c.avx2;  // x86: AVX2 is the baseline of the SIMD kernels, AVX-VNNI / AVX-512 on top when present
    o.xisa = c.best_x86();
    o.mm = o.usdot = o.v8 = o.fml = false;
#endif
}

// --kernel K (every program's switch): scalar | neon (the CPU's SIMD kernels without mm) | mm | avx2 | avxvnni | avx512.
// An x86 name on ARM means neon, an ARM name on x86 the CPU's best x86 family. Returns false for an unknown name.
static bool kernel_option(Options &o, const std::string &k, const CpuFeatures &c = cpu_features()) {
    if (k == "scalar") { o.neon = false; o.mm = false; return true; }
    if (k == "neon" || k == "simd") { o.neon = true; o.mm = false; o.xisa = c.best_x86(); return true; }
    if (k == "mm") { o.neon = true; o.mm = true; o.xisa = c.best_x86(); return true; }
    const int x = k == "avx2" ? 1 : k == "avxvnni" || k == "vnni" ? 2 : k == "avx512" ? 3 : 0;
    if (!x) return false;
    o.neon = true;
    o.mm = false;
    o.xisa = x;
    return true;
}

// After the command line: a path the CPU lacks is refused (never run, so never SIGILL), with a message on stderr.
// Prints the final choice ("[cpu] ..."); returns it as a string too.
static std::string cpu_resolve(Options &o, const CpuFeatures &c = cpu_features(), bool print = true) {
    auto refuse = [&](bool &flag, bool have, const char *what, const char *needs) {
        if (flag && !have) {
            fprintf(stderr, "[cpu] %s needs %s, which this CPU does not have: switched off\n", what, needs);
            flag = false;
        }
    };
#ifdef __aarch64__
    refuse(o.neon, c.dotprod, "NEON kernels", "dotprod");
    refuse(o.mm, c.i8mm, "--kernel mm", "i8mm");
    refuse(o.usdot, c.i8mm, "USDOT", "i8mm");
    refuse(o.v8, c.i8mm, "v8 (int8 value cache)", "i8mm");
    refuse(o.fml, c.fhm, "fml (FMLAL scores)", "fp16fml");
    if (!o.neon) o.mm = false;
#else
    o.mm = o.usdot = o.v8 = o.fml = false;  // ARM families
    refuse(o.neon, c.avx2, "x86 SIMD kernels", "avx2 + fma + f16c");
    if (o.neon) {
        if (o.xisa == X86_AVX512 && !c.avx512) {
            fprintf(stderr, "[cpu] --kernel avx512 needs avx512f/bw/vl/vnni, which this CPU does not have: %s instead\n", x86_name(c.best_x86()));
            o.xisa = c.best_x86();
        }
        if (o.xisa == X86_AVXVNNI && !c.avxvnni) {
            fprintf(stderr, "[cpu] --kernel avxvnni needs avx-vnni, which this CPU does not have: avx2 instead\n");
            o.xisa = X86_AVX2;
        }
        if (o.xisa < X86_AVX2 || o.xisa > X86_AVX512) o.xisa = c.best_x86();
    } else {
        o.xisa = X86_NONE;
    }
    char buf[512];
    snprintf(buf, sizeof buf, "[cpu] features:%s%s%s%s | linear: %s | attention: %s | quantizer: %s",
             c.avx2 ? " avx2 fma f16c" : "", c.avxvnni ? " avx-vnni" : "", c.avx512 ? " avx512-vnni" : "",
             g_x86_emu512 ? " (emulated)" : "",
             o.xisa == X86_AVX512 ? "avx512 (VPDPWSSD, 16 rows per vector)" : o.xisa == X86_AVXVNNI ? "avxvnni (VPDPWSSD, 8 rows)"
                 : o.xisa == X86_AVX2 ? "avx2 (VPMADDWD, 8 rows)" : "scalar",
             o.neon ? "avx2 (8 keys per vector)" : "scalar", o.neon ? "avx2" : "scalar");
    if (print) fprintf(stderr, "%s\n", buf);
    return buf;
#endif
#ifdef __aarch64__
    char buf[512];
    snprintf(buf, sizeof buf,
             "[cpu] features:%s%s%s%s | linear: %s | q8 low byte: %s | attention scores: %s, values: %s",
             c.dotprod ? " dotprod" : "", c.fp16 ? " fp16" : "", c.i8mm ? " i8mm" : "", c.fhm ? " fp16fml" : "",
             o.mm ? "mm (USMMLA/SMMLA)" : o.neon ? "neon (SDOT/UDOT)" : "scalar",
             o.usdot ? "USDOT" : "SDOT + code sums", o.fml ? "fml (FMLAL)" : "fp32",
             o.v8 ? "v8 (int8 cache, SMMLA)" : "fp16");
    if (print) fprintf(stderr, "%s\n", buf);
    return buf;
#endif
}

// the linear kernels in one word (log lines)
static std::string kernel_name(const Options &o) {
#ifdef __aarch64__
    return o.mm ? "mm" : o.neon ? "neon" : "scalar";
#else
    return o.neon && o.xisa ? x86_name(o.xisa) : "scalar";
#endif
}

// Packs a linear layer for the kernels the options choose (x86 blocks, the mm layout or the NEON quads).
static void pack_lin(Lin &l, const Options &o) {
#ifndef __aarch64__
    if (o.neon && o.xisa) { l.pack_x86(x86_rows(o.xisa)); return; }
#endif
    if (o.mm) l.pack_mm();
    else l.pack();
}

struct Model {
    int64_t H = 0, NL = 0, nq = 0, nkv = 0, I = 0, n_local = 0, S = 0, W = 0;
    float eps = 1e-6f, theta = 1e6f;
    struct Layer { const float *in_norm, *post_norm, *q_norm, *k_norm; Lin qkv, o, gate_up, down; };
    std::vector<Layer> layers;
    const float *norm = nullptr;
    Lin fc1, fc2, fc2c;  // fc2c: coarse 4-bit copy of fc2 for the two-stage head
    std::vector<int32_t> cand, qlist;
    std::vector<float> zc;
    int64_t h2_miss = 0, h2_steps = 0, h2_rows = 0;
    kv_t *kv = nullptr;  // [layer][k|v][kv head][S][HD]
    int8_t *k8 = nullptr;   // coarse attention: int8 keys [layer][kv head][S][HD] ...
    float *k8s = nullptr;   // ... and their row scales [layer][kv head][S]
    std::vector<float> cbuf;  // per attention task: lower/upper bounds and sums
    int8_t *v8 = nullptr;   // int8 values, transposed per head (v8_index) [layer][kv head][S * HD] ...
    float *v8s = nullptr;   // ... and their row scales [layer][kv head][S]
    std::vector<float> X, bh, bq, ba, by, sbuf, pbuf;  // hidden states [MB][H]; work rows [MB][W]
    const float *hid = nullptr;  // hidden state of the last token of the last step
    Act acts[MB];
    Pool *pool = nullptr;
    Options opt;
    double t_gemv = 0, t_attn = 0, t_head = 0, t_quant = 0, t_a_scores = 0, t_a_soft = 0, t_a_vals = 0;
    double st_gate[5] = {0, 0, 0, 0, 0}, st_prod[5] = {0, 0, 0, 0, 0}, st_n = 0;  // --act-stats
    double st_drop = 0, st_dn = 0;
    std::atomic<int64_t> kept{0};  // V rows read
    int64_t v_rows = 0;            // V rows in range

    void load(const File &f, int64_t max_len) {
        const int32_t *c = (const int32_t *)f.get("cfg").p;
        H = c[0]; NL = c[1]; nq = c[2]; nkv = c[3]; I = c[5]; n_local = c[6];
        if (c[4] != HD) { fprintf(stderr, "head_dim must be %d\n", HD); exit(2); }
        const float *cf = (const float *)f.get("cfg_f").p;
        eps = cf[0];
        theta = cf[1];
        layers.resize(NL);
        for (int64_t l = 0; l < NL; l++) {
            const std::string p = "L" + std::to_string(l) + ".";
            Layer &L = layers[l];
            L.in_norm = (const float *)f.get(p + "in_norm").p;
            L.post_norm = (const float *)f.get(p + "post_norm").p;
            L.q_norm = (const float *)f.get(p + "q_norm").p;
            L.k_norm = (const float *)f.get(p + "k_norm").p;
            L.qkv.load(f, p + "qkv");
            L.o.load(f, p + "o");
            L.gate_up.load(f, p + "gate_up");
            L.down.load(f, p + "down");
        }
        norm = (const float *)f.get("norm").p;
        fc1.load(f, "fc1");
        fc2.load(f, "fc2");
        if (opt.head2 > 0 || opt.head2_build) fc2c.coarse_of(fc2);
        S = (max_len + 7) / 8 * 8;
        kv = (kv_t *)big_alloc((size_t)NL * 2 * nkv * S * HD * sizeof(kv_t));
        k8 = (int8_t *)big_alloc((size_t)NL * nkv * S * HD);
        k8s = (float *)big_alloc((size_t)NL * nkv * S * sizeof(float));
        cbuf.resize(nkv * ((S + 127) / 128) * 8);
        v8 = (int8_t *)big_alloc((size_t)NL * nkv * S * HD);
        v8s = (float *)big_alloc((size_t)NL * nkv * S * sizeof(float));
        W = std::max<int64_t>({H, (nq + 2 * nkv) * HD, 2 * I, fc1.N, (fc2.N + 3) / 4 * 4});
        X.resize(MB * H);
        for (auto *v : {&bh, &bq, &ba, &by}) v->resize(MB * W);
        sbuf.resize(nkv * (nq / nkv) * (S + 8));
        pbuf.resize(nkv * ((S + 127) / 128) * (nq / nkv) * HD);
        for (auto &a : acts) a.resize(std::max<int64_t>({H, I, nq * HD, fc1.N}));
    }
    size_t pack_all() {
        size_t b = 0;
        for (auto &L : layers)
            for (Lin *x : {&L.qkv, &L.o, &L.gate_up, &L.down}) {
                pack_lin(*x, opt);
                b += x->packed_bytes();
            }
        pack_lin(fc1, opt);
        pack_lin(fc2, opt);
        if (opt.head2 > 0 || opt.head2_build) pack_lin(fc2c, opt);
        return b + fc1.packed_bytes() + fc2.packed_bytes();
    }

    // y[m] = W x[m] for M rows (rows W floats apart).
    void linear(const Lin &L, const float *x, float *y, int M = 1) {
        double t0 = now_s();
        if (L.kind == 2) {
            pool->run(L.N, 32, [&](int64_t a, int64_t b) {
                for (int64_t n = a; n < b; n++) {
                    const float *w = L.wf + n * L.K;
                    for (int m = 0; m < M; m++) {
                        const float *xm = x + m * W;
                        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        int64_t k = 0;
                        for (; k + 8 <= L.K; k += 8)
                            for (int j = 0; j < 8; j++) acc[j] += w[k + j] * xm[k + j];
                        float t = ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
                        for (; k < L.K; k++) t += w[k] * xm[k];
                        y[m * W + n] = t + (L.bias ? L.bias[n] : 0.f);
                    }
                }
            });
            t_gemv += now_s() - t0;
            return;
        }
#ifndef __aarch64__
        if (opt.neon && opt.xisa && L.xvr == x86_rows(opt.xisa)) {  // x86 SIMD: blocks of 8 / 16 rows, M rows per pass
            for (int m = 0; m < M; m++) quantize_x86(x + m * W, L.K, acts[m], opt.act_bits);
            const double t1 = now_s();
            t_quant += t1 - t0;
            const int64_t ch = std::max<int64_t>(1, opt.chunk * 4 / L.xvr / (M > 1 ? 4 : 1));
            pool->run(L.NB, ch, [&](int64_t a, int64_t b) { x86_gemv(opt.xisa, L, acts, M, y, W, a, b); }, true);
            t_gemv += now_s() - t1;
            return;
        }
#endif
        for (int m = 0; m < M; m++) quantize(x + m * W, L.K, acts[m], opt.act_bits, opt.mm);
        double t1 = now_s();
        t_quant += t1 - t0;
#ifdef __aarch64__
        if (opt.neon) {
            const int bits = opt.act_bits;
            if (opt.mm) {
                pool->run(L.NQ, std::max<int64_t>(1, opt.chunk / (M > 1 ? 4 : 1)), [&](int64_t a, int64_t b) {
                    if (L.kind == 0) gemv_q4_mm(L, acts, M, y, W, a, b);
                    else gemv_q8_mm(L, acts, M, y, W, a, b);
                }, true);
            } else if (M == 1) {
                pool->run(L.NQ, opt.chunk, [&](int64_t a, int64_t b) {
                    if (L.kind == 0) gemv_q4_neon(L, acts[0], y, a, b, bits);
                    else if (opt.usdot) gemv_q8_neon_usdot(L, acts[0], y, a, b, bits);
                    else gemv_q8_neon_sdot(L, acts[0], y, a, b, bits);
                });
            } else {
                pool->run(L.NQ, std::max<int64_t>(1, opt.chunk / 4), [&](int64_t a, int64_t b) {
                    if (L.kind == 0) gemv_q4_neon_m(L, acts, M, y, W, a, b);
                    else if (opt.usdot) gemv_q8_neon_m_usdot(L, acts, M, y, W, a, b);
                    else gemv_q8_neon_m_sdot(L, acts, M, y, W, a, b);
                });
            }
            t_gemv += now_s() - t1;
            return;
        }
#endif
        for (int m = 0; m < M; m++)
            pool->run(L.N, opt.chunk * 4, [&](int64_t a, int64_t b) { gemv_scalar(L, acts[m], y + m * W, a, b); });
        t_gemv += now_s() - t1;
    }

    // One query token (q heads at q) over cache rows 0..t of one layer; out [nq * HD].
    void attention(const float *q, const kv_t *K, const kv_t *V, int64_t t, float *a, int64_t layer = 0,
                   int64_t r0 = 0) {
        const float scale = 1.f / std::sqrt((float)HD);
        const int rep = (int)(nq / nkv);
#ifdef __aarch64__
        // rows r0..t; whole blocks from b0 * BR are scored, the rows before r0 get weight 0
        const int64_t b0 = r0 / BR, Ln = t + 1, nb = (Ln + BR - 1) / BR - b0, st = S + 8, nt = nkv * nb;
        float *sc = sbuf.data(), *part = pbuf.data();
        const double tp0 = now_s();
        if (r0 == 0 && opt.coarse && opt.vskip > 0.f && Ln >= 192) {
            // 1) coarse scores of all rows from the int8 keys; 2) exact scores and values of the rows that can matter
            int8_t q8[64 * HD];
            float qf[64], cb[64], thr[64], m0[64];
            for (int64_t hq = 0; hq < nq; hq++) {
                const float *qr = q + hq * HD;
                float mx = 0.f, l1 = 0.f;
                for (int d = 0; d < HD; d++) { mx = std::max(mx, std::fabs(qr[d])); l1 += std::fabs(qr[d]); }
                const float inv = mx > 0.f ? 127.f / mx : 0.f, qs = mx / 127.f;
                for (int d = 0; d < HD; d++) q8[hq * HD + d] = (int8_t)std::lrintf(qr[d] * inv);
                qf[hq] = scale * qs;
                // |exact - coarse| <= scale * (|dk| . |q| + |k8 ks| . |dq|) <= scale * ks * (l1 / 2 + 64 * mx)
                cb[hq] = scale * (0.5f * l1 + 64.f * mx);
            }
            const int8_t *K8 = k8 + layer * nkv * S * HD;
            const float *KS = k8s + layer * nkv * S;
            float *bnd = cbuf.data();  // per task: lb[2], ub[2], sum[2]
            pool->run(nt, 1, [&](int64_t a0, int64_t a1) {
                for (int64_t k = a0; k < a1; k++) {
                    const int64_t hh = k / nb, j0 = (k % nb) * BR;
                    attn_coarse(q8 + hh * rep * HD, qf + hh * rep, cb + hh * rep, K8 + hh * S * HD, KS + hh * S, rep, j0,
                                std::min(Ln, j0 + BR), sc + hh * rep * st, st, bnd + k * 8, bnd + k * 8 + 2);
                }
            });
            const float T = -std::log(opt.vskip);
            for (int64_t hq = 0; hq < nq; hq++) {
                const int64_t hh = hq / rep, r = hq % rep;
                float lb = -INFINITY, ub = -INFINITY;
                for (int64_t b = 0; b < nb; b++) {
                    lb = std::max(lb, bnd[(hh * nb + b) * 8 + r]);
                    ub = std::max(ub, bnd[(hh * nb + b) * 8 + 2 + r]);
                }
                thr[hq] = lb - T;  // rows whose upper bound is below this have weight < vskip
                m0[hq] = ub;
            }
            pool->run(nt, 1, [&](int64_t a0, int64_t a1) {
                for (int64_t k = a0; k < a1; k++) {
                    const int64_t hh = k / nb, j0 = (k % nb) * BR;
                    kept.fetch_add(attn_fine(q + hh * rep * HD, K + hh * S * HD, V + hh * S * HD, KS + hh * S,
                                             sc + hh * rep * st, cb + hh * rep, thr + hh * rep, m0 + hh * rep, rep, j0,
                                             std::min(Ln, j0 + BR), st, scale, part + k * rep * HD, bnd + k * 8 + 4),
                                   std::memory_order_relaxed);
                }
            });
            v_rows += nkv * Ln;
            for (int64_t hq = 0; hq < nq; hq++) {
                const int64_t hh = hq / rep, r = hq % rep;
                float32x4_t o[HD / 4];
                for (int i = 0; i < HD / 4; i++) o[i] = vdupq_n_f32(0.f);
                float sum = 0.f;
                for (int64_t b = 0; b < nb; b++) {
                    const float *src = part + ((hh * nb + b) * rep + r) * HD;
                    for (int i = 0; i < HD / 4; i++) o[i] = vaddq_f32(o[i], vld1q_f32(src + 4 * i));
                    sum += bnd[(hh * nb + b) * 8 + 4 + r];
                }
                for (int i = 0; i < HD / 4; i++) vst1q_f32(a + hq * HD + 4 * i, vmulq_n_f32(o[i], 1.f / sum));
            }
            return;
        }
        float16_t q16[64 * HD];
        if (opt.fml)
            for (int64_t d = 0; d < nq * HD; d++) q16[d] = (float16_t)q[d];
        pool->run(nt, Ln < 96 ? nt : 1, [&](int64_t a0, int64_t a1) {
            for (int64_t k = a0; k < a1; k++) {
                const int64_t hh = k / nb, j0 = (b0 + k % nb) * BR;
                if (opt.fml)
                    attn_scores_fml(q16 + hh * rep * HD, K + hh * S * HD, rep, j0, std::min(Ln, j0 + BR), scale,
                                    sc + hh * rep * st, st);
                else
                    attn_scores(q + hh * rep * HD, K + hh * S * HD, rep, j0, std::min(Ln, j0 + BR), scale,
                                sc + hh * rep * st, st);
            }
        });
        const double tp1 = now_s();
        float inv[64];
        pool->run(nq, Ln < 256 ? nq : 1, [&](int64_t h0, int64_t h1) {
            for (int64_t hq = h0; hq < h1; hq++) {
                inv[hq] = 1.f / softmax_num(sc + hq * st + r0, Ln - r0);
                for (int64_t j = b0 * BR; j < r0; j++) sc[hq * st + j] = 0.f;
            }
        });
        const double tp2 = now_s();
        t_a_scores += tp1 - tp0;
        t_a_soft += tp2 - tp1;
        if (opt.v8) {
            const int8_t *V8 = v8 + (size_t)layer * nkv * S * HD;
            const float *VS = v8s + layer * nkv * S;
            pool->run(nt, Ln < 96 ? nt : 1, [&](int64_t a0, int64_t a1) {
                for (int64_t k = a0; k < a1; k++) {
                    const int64_t hh = k / nb, j0 = (b0 + k % nb) * BR;
                    attn_values8(sc + hh * rep * st, V8 + (size_t)hh * S * HD, VS + hh * S, rep, j0,
                                 std::min(Ln, j0 + BR), st, S, part + k * rep * HD);
                }
            });
        } else
        pool->run(nt, Ln < 96 ? nt : 1, [&](int64_t a0, int64_t a1) {
            for (int64_t k = a0; k < a1; k++) {
                const int64_t hh = k / nb, j0 = (b0 + k % nb) * BR;
                kept.fetch_add(attn_values(sc + hh * rep * st, V + hh * S * HD, rep, j0, std::min(Ln, j0 + BR), st,
                                           part + k * rep * HD, opt.vskip), std::memory_order_relaxed);
            }
        });
        v_rows += nkv * Ln;
        t_a_vals += now_s() - tp2;
        for (int64_t hq = 0; hq < nq; hq++) {
            const int64_t hh = hq / rep, r = hq % rep;
            float32x4_t o[HD / 4];
            for (int i = 0; i < HD / 4; i++) o[i] = vdupq_n_f32(0.f);
            for (int64_t b = 0; b < nb; b++) {
                const float *src = part + ((hh * nb + b) * rep + r) * HD;
                for (int i = 0; i < HD / 4; i++) o[i] = vaddq_f32(o[i], vld1q_f32(src + 4 * i));
            }
            for (int i = 0; i < HD / 4; i++) vst1q_f32(a + hq * HD + 4 * i, vmulq_n_f32(o[i], inv[hq]));
        }
#else
        const bool x86 = opt.neon && opt.xisa;
        pool->run(nkv, t < 96 ? nkv : 1, [&](int64_t h0, int64_t h1) {
            for (int64_t hh = h0; hh < h1; hh++) {
                if (x86)
                    attend_head_x86(q + hh * rep * HD, K + (hh * S + r0) * HD, V + (hh * S + r0) * HD, rep, t + 1 - r0,
                                    scale, a + hh * rep * HD, sbuf.data() + hh * rep * (S + 8), opt.vskip);
                else
                    attend_head(q + hh * rep * HD, K + (hh * S + r0) * HD, V + (hh * S + r0) * HD, rep, t + 1 - r0, scale,
                                a + hh * rep * HD, sbuf.data() + hh * rep * (S + 8), opt.vskip);
            }
        });
#endif
    }

    // M consecutive tokens (embeddings x_in [M][H]) at cache rows t0.., rotated to pos[m]. Each token sees the
    // cache up to its own row. Leaves the last token's hidden state in hid.
    // wrow / ar0 / ar1 (optional, [M]): cache row each token is written to and the rows [ar0, ar1) it attends to.
    std::function<void(int64_t, const float *, int)> layer_hook;  // (layer, hidden states [M][H], M) after each layer
    // (layer, cache row, kv head, key after k_norm before RoPE [HD], value [HD]) for every key / value row a step writes
    std::function<void(int64_t, int64_t, int64_t, const float *, const float *)> kv_hook;
    int last_skip = 0;  // the first last_skip tokens of a step only write their keys / values in the last layer
    double t_lin[4] = {0, 0, 0, 0}, t_kvw = 0, t_other = 0;  // step(): qkv / o / gate_up / down passes, cache writes, rest
    // RoPE rotation of position p: cos / sin [HD / 2] (what step() applies to the queries and keys of a token at p)
    void rope_angles(float p, float *cs, float *sn) const {
        for (int i = 0; i < HD / 2; i++) {
            const float invf = 1.f / std::pow(theta, (float)(2 * i) / (float)HD);
            const float ang = p * invf;
            cs[i] = std::cos(ang);
            sn[i] = std::sin(ang);
        }
    }
    // One key / value row into the cache of layer l, kv head i, row `row`: kr the key with RoPE applied, vr the value
    // (fp32); the fp16 / fp32 rows, the int8 transposed values and (coarse) the int8 keys, as step() writes them.
    void write_kv(int64_t l, int64_t i, int64_t row, const float *kr, const float *vr) {
        kv_t *K = kv + (l * 2) * nkv * S * HD, *V = kv + (l * 2 + 1) * nkv * S * HD;
        kv_t *kd = K + (i * S + row) * HD, *vd = V + (i * S + row) * HD;
        if (opt.kv_sim8) {  // quality simulation of an int8 KV cache: rows rounded to int8, per-row scale
            float km = 0.f, vm = 0.f;  // kv_sim8: 1 keys and values, 2 keys only, 3 values only
            for (int d = 0; d < HD; d++) {
                km = std::max(km, std::fabs(kr[d]));
                vm = std::max(vm, std::fabs(vr[d]));
            }
            const float ks = km / 127.f, vs = vm / 127.f;
            for (int d = 0; d < HD; d++) {
                kd[d] = (kv_t)(opt.kv_sim8 == 3 ? kr[d] : ks > 0 ? std::nearbyint(kr[d] / ks) * ks : 0.f);
                vd[d] = (kv_t)(opt.kv_sim8 == 2 ? vr[d] : vs > 0 ? std::nearbyint(vr[d] / vs) * vs : 0.f);
            }
        } else {
            for (int d = 0; d < HD; d++) kd[d] = (kv_t)kr[d];
            if (!opt.v8 || opt.keep_v16)
                for (int d = 0; d < HD; d++) vd[d] = (kv_t)vr[d];
        }
        {  // int8 values, transposed
            float vm = 0.f;
#ifdef __aarch64__
            float32x4_t vmx = vdupq_n_f32(0.f);
            for (int d = 0; d < HD; d += 4) vmx = vmaxq_f32(vmx, vabsq_f32(vld1q_f32(vr + d)));
            vm = vmaxvq_f32(vmx);
#else
            for (int d = 0; d < HD; d++) vm = std::max(vm, std::fabs(vr[d]));
#endif
            const float inv = vm > 0.f ? 127.f / vm : 0.f;
            int8_t *vh = v8 + (size_t)(l * nkv + i) * S * HD;
            int8_t tmp[HD];
#ifdef __aarch64__
            for (int d = 0; d < HD; d += 8) {
                const int32x4_t c0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(vr + d), inv));
                const int32x4_t c1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(vr + d + 4), inv));
                vst1_s8(tmp + d, vqmovn_s16(vcombine_s16(vqmovn_s32(c0), vqmovn_s32(c1))));
            }
#else
            for (int d = 0; d < HD; d++) tmp[d] = (int8_t)std::lrintf(vr[d] * inv);
#endif
            {  // column d of row j sits at base(d) + (j & 7): bases of the 128 columns are 8 bytes apart
                for (int d = 0; d < HD; d++) vh[v8_index(S, d, row)] = tmp[d];
            }
            v8s[(l * nkv + i) * S + row] = vm / 127.f;
        }
        if (opt.coarse) {  // int8 copy of the key row for the coarse attention pass
            float km = 0.f;
            for (int d = 0; d < HD; d++) km = std::max(km, std::fabs(kr[d]));
            const float inv = km > 0.f ? 127.f / km : 0.f;
            int8_t *k8d = k8 + ((l * nkv + i) * S + row) * HD;
            for (int d = 0; d < HD; d++) k8d[d] = (int8_t)std::lrintf(kr[d] * inv);
            k8s[(l * nkv + i) * S + row] = km / 127.f;
        }
    }
    void step(const float *x_in, const float *pos, int64_t t0, int M = 1, const int64_t *wrow = nullptr,
              const int64_t *ar0 = nullptr, const int64_t *ar1 = nullptr) {
        float cs[MB][HD / 2], sn[MB][HD / 2];
        for (int m = 0; m < M; m++) rope_angles(pos[m], cs[m], sn[m]);
        float *h = bh.data(), *qkv = bq.data(), *a = ba.data(), *y = by.data(), *x = X.data();
        memcpy(x, x_in, (size_t)M * H * sizeof(float));
        for (int64_t l = 0; l < NL; l++) {
            Layer &L = layers[l];
            kv_t *K = kv + (l * 2) * nkv * S * HD, *V = kv + (l * 2 + 1) * nkv * S * HD;
            double tp = now_s();
            for (int m = 0; m < M; m++) rmsnorm(x + m * H, L.in_norm, H, eps, h + m * W);
            t_other += now_s() - tp; tp = now_s();
            linear(L.qkv, h, qkv, M);
            t_lin[0] += now_s() - tp; tp = now_s();
            for (int m = 0; m < M; m++) {
                float *qm = qkv + m * W;
                const int64_t row = wrow ? wrow[m] : t0 + m;
                for (int64_t i = 0; i < nq + nkv; i++) {
                    float *v = qm + i * HD;
                    rmsnorm(v, i < nq ? L.q_norm : L.k_norm, HD, eps, v);
                    if (kv_hook && i >= nq) kv_hook(l, row, i - nq, v, qm + (nkv + i) * HD);
                    rope(v, cs[m], sn[m]);
                }
                for (int64_t i = 0; i < nkv; i++) write_kv(l, i, row, qm + (nq + i) * HD, qm + (nq + nkv + i) * HD);
            }
            t_kvw += now_s() - tp;
            const int ms = l == NL - 1 ? std::min(last_skip, M) : 0;  // rows whose output nobody reads
            if (ms >= M) break;
            double ta = now_s();
            for (int m = ms; m < M; m++)
                attention(qkv + m * W, K, V, ar1 ? ar1[m] - 1 : t0 + m, a + m * W, l, ar0 ? ar0[m] : 0);
            t_attn += now_s() - ta;
            tp = now_s();
            linear(L.o, a + ms * W, y + ms * W, M - ms);
            t_lin[1] += now_s() - tp; tp = now_s();
            for (int m = ms; m < M; m++) {
                float *xm = x + m * H;
                const float *ym = y + m * W;
                for (int64_t i = 0; i < H; i++) xm[i] += ym[i];
                rmsnorm(xm, L.post_norm, H, eps, h + m * W);
            }
            t_other += now_s() - tp; tp = now_s();
            linear(L.gate_up, h + ms * W, a + ms * W, M - ms);
            t_lin[2] += now_s() - tp; tp = now_s();
            if (opt.act_stats)
                for (int m = 0; m < M; m++) {  // how small are the gate values and the products entering `down`?
                    const float *am = a + m * W;
                    float gmax = 0.f, pmax = 0.f;
                    for (int64_t k = 0; k < I; k++) {
                        const float sg = am[k] / (1.f + std::exp(-am[k]));
                        gmax = std::max(gmax, std::fabs(sg));
                        pmax = std::max(pmax, std::fabs(sg * am[I + k]));
                    }
                    for (int64_t k = 0; k < I; k++) {
                        const float sg = std::fabs(am[k] / (1.f + std::exp(-am[k]))), pr = sg * std::fabs(am[I + k]);
                        for (int b = 0; b < 5; b++) {
                            const float th = std::pow(10.f, -(float)(b + 1));  // 1e-1 .. 1e-5 of the maximum
                            st_gate[b] += sg < th * gmax;
                            st_prod[b] += pr < th * pmax;
                        }
                    }
                    st_n += I;
                }
            for (int m = ms; m < M; m++) {
                float *am = a + m * W;
                pool->run(I, 512, [&](int64_t i0, int64_t i1) { silu_mul(am, i0, i1, I); });
            }
            if (opt.mlp_drop > 0.f)  // simulation: entries of the `down` input below mlp_drop * row maximum are zeroed
                for (int m = 0; m < M; m++) {
                    float *am = a + m * W, amax = 0.f;
                    for (int64_t k = 0; k < I; k++) amax = std::max(amax, std::fabs(am[k]));
                    const float th = opt.mlp_drop * amax;
                    for (int64_t k = 0; k < I; k++)
                        if (std::fabs(am[k]) < th) { am[k] = 0.f; st_drop++; }
                    st_dn += I;
                }
            t_other += now_s() - tp; tp = now_s();
            linear(L.down, a + ms * W, y + ms * W, M - ms);
            t_lin[3] += now_s() - tp; tp = now_s();
            for (int m = ms; m < M; m++) {
                float *xm = x + m * H;
                const float *ym = y + m * W;
                for (int64_t i = 0; i < H; i++) xm[i] += ym[i];
            }
            t_other += now_s() - tp;
            if (layer_hook) layer_hook(l, x, M);
        }
        hid = x + (size_t)(M - 1) * H;
    }

    // ---- draft head for speculative decoding (linears as q8)
    bool has_draft = false;
    const float *d_nh[2], *d_ne[2], *d_bn[2], *d_no[2];  // LayerNorm weight, bias
    Lin d_ih, d_ie, d_ba, d_bb, d_bott, d_out;
    const uint16_t *embed16 = nullptr;  // model input embeddings of the local ids, fp16 [n_local][H]
    std::vector<float> dq;
    double t_draft = 0;

    void load_draft(const File &f, const File &fe) {
        auto ln = [&](const char *n, const float **dst) {
            dst[0] = (const float *)f.get(std::string(n) + ".w").p;
            dst[1] = (const float *)f.get(std::string(n) + ".b").p;
        };
        ln("nh", d_nh); ln("ne", d_ne); ln("bn", d_bn); ln("no", d_no);
        Lin *ls[6] = {&d_ih, &d_ie, &d_ba, &d_bb, &d_bott, &d_out};
        const char *names[6] = {"ih", "ie", "ba", "bb", "bott", "out"};
        for (int i = 0; i < 6; i++) {
            ls[i]->load(f, names[i]);
            pack_lin(*ls[i], opt);
        }
        embed16 = (const uint16_t *)fe.get("embed").p;
        dq.resize((d_out.N + 3) / 4 * 4 + 8);
        has_draft = true;
    }
    void embed_row(int tok, float *out) const {
        const uint16_t *e = embed16 + (size_t)tok * H;
        for (int64_t i = 0; i < H; i++) out[i] = h2f(e[i]);
    }
    static void layernorm(const float *x, const float *const *wb, int64_t n, float *out) {
        double mean = 0, var = 0;
        for (int64_t i = 0; i < n; i++) mean += x[i];
        mean /= (double)n;
        for (int64_t i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
        const float r = 1.f / std::sqrt((float)(var / (double)n) + 1e-5f), mu = (float)mean;
        for (int64_t i = 0; i < n; i++) out[i] = (x[i] - mu) * r * wb[0][i] + wb[1][i];
    }
    static void gelu(float *x, int64_t n) {
        for (int64_t i = 0; i < n; i++) x[i] = 0.5f * x[i] * (1.f + std::erf(x[i] * 0.70710678f));
    }
    // Draft logits for the token after `tok`, from the hidden state hrow that tok's logits were computed from.
    const float *draft(const float *hrow, int tok) {
        const double t0 = now_s();
        float *r0 = by.data(), *r1 = r0 + W, *r2 = r1 + W, *r3 = r2 + W;
        const int64_t Dh = d_ih.N;
        rmsnorm(hrow, norm, H, eps, r2);  // the head reads the state after the model's final norm
        layernorm(r2, d_nh, H, r0);
        linear(d_ih, r0, r1);
        embed_row(tok, r0);
        layernorm(r0, d_ne, H, r2);
        linear(d_ie, r2, r3);
        for (int64_t i = 0; i < Dh; i++) r1[i] += r3[i];
        layernorm(r1, d_bn, Dh, r0);
        linear(d_ba, r0, r2);
        gelu(r2, d_ba.N);
        linear(d_bb, r2, r3);
        for (int64_t i = 0; i < Dh; i++) r1[i] += r3[i];
        gelu(r1, Dh);
        layernorm(r1, d_no, Dh, r2);
        linear(d_bott, r2, r3);
        linear(d_out, r3, dq.data());
        t_draft += now_s() - t0;
        return dq.data();
    }

    // Audio head on the current hidden state: logits [n_local].
    void head(float *logits, const float *hrow = nullptr) {
        double t0 = now_s();
        float *h = bh.data(), *y = bq.data(), *z = ba.data();
        rmsnorm(hrow ? hrow : hid, norm, H, eps, h);
        linear(fc1, h, y);
        int64_t i = 0;
#ifdef __aarch64__
        for (; i + 4 <= fc1.N; i += 4) {  // mish = x * tanh(softplus(x)) = x * (1 - u^2) / (1 + u^2), u = sigmoid(-x)
            const float32x4_t x = vld1q_f32(y + i);
            const float32x4_t e = vexp_neg(vnegq_f32(vabsq_f32(x)));  // exp(-|x|)
            const float32x4_t den = vaddq_f32(e, vdupq_n_f32(1.f));
            const float32x4_t u = vdivq_f32(vbslq_f32(vcgezq_f32(x), e, vdupq_n_f32(1.f)), den);
            const float32x4_t u2 = vmulq_f32(u, u);
            vst1q_f32(y + i, vmulq_f32(x, vdivq_f32(vsubq_f32(vdupq_n_f32(1.f), u2), vaddq_f32(vdupq_n_f32(1.f), u2))));
        }
#endif
        for (; i < fc1.N; i++) {  // mish; softplus is linear above 20 (exp overflow)
            const float v = y[i];
            const float sp = v > 20.f ? v : std::log1p(std::exp(v));
            y[i] = v * std::tanh(sp);
        }
        if (opt.head2 > 0) {
            // 1) coarse logits of all rows from the 4-bit copy; 2) exact logits of the best head2 rows (whole quads)
            linear(fc2c, y, z);
            zc.assign(z, z + fc2.N);
            cand.resize(fc2.N);
            for (int64_t i2 = 0; i2 < fc2.N; i2++) cand[i2] = (int32_t)i2;
            const int64_t nc = std::min<int64_t>(opt.head2, fc2.N);
            std::nth_element(cand.begin(), cand.begin() + nc, cand.end(),
                             [&](int32_t a, int32_t b) { return zc[a] > zc[b]; });
            std::vector<uint8_t> need((fc2.N + 3) / 4, 0);
            for (int64_t i2 = 0; i2 < nc; i2++) need[cand[i2] / 4] = 1;
            for (int64_t i2 = 16384; i2 < fc2.N; i2++) need[i2 / 4] = 1;  // EOS / marker rows: always exact
            float *ex = by.data();
            if (opt.head2_check) {  // exact logits of everything, to count misses of the true top 50
                linear(fc2, y, ex);
                std::vector<int32_t> top(fc2.N);
                for (int64_t i2 = 0; i2 < fc2.N; i2++) top[i2] = (int32_t)i2;
                std::nth_element(top.begin(), top.begin() + 50, top.end(), [&](int32_t a, int32_t b) { return ex[a] > ex[b]; });
                bool miss = false;
                for (int i2 = 0; i2 < 50; i2++) miss |= !need[top[i2] / 4];
                h2_miss += miss;
                for (int64_t q = 0; q < (int64_t)need.size(); q++)
                    if (need[q]) { h2_rows += 4; for (int r = 0; r < 4 && q * 4 + r < fc2.N; r++) z[q * 4 + r] = ex[q * 4 + r]; }
            } else {
                // quantize() already ran for y in linear(fc2c): acts[0] holds it (same activations for fc2)
                qlist.clear();
                for (int64_t q = 0; q < (int64_t)need.size(); q++)
                    if (need[q]) qlist.push_back((int32_t)q);
                h2_rows += 4 * (int64_t)qlist.size();
                const double tg = now_s();
                pool->run((int64_t)qlist.size(), 8, [&](int64_t a0, int64_t a1) {
                    for (int64_t k = a0; k < a1; k++) {
                        const int64_t q = qlist[k];
#ifdef __aarch64__
                        if (opt.mm) { gemv_q8_mm(fc2, acts, 1, z, W, q, q + 1); continue; }
#endif
                        gemv_scalar(fc2, acts[0], z, q * 4, std::min<int64_t>(q * 4 + 4, fc2.N));
                    }
                });
                t_gemv += now_s() - tg;
                if (opt.head2_mask)  // sampling: only rows with exact logits are eligible
                    for (int64_t q = 0; q < (int64_t)need.size(); q++)
                        if (!need[q])
                            for (int r = 0; r < 4 && q * 4 + r < fc2.N; r++) z[q * 4 + r] = -1e30f;
            }
            h2_steps++;
        } else {
            linear(fc2, y, z);
        }
        memcpy(logits, z, n_local * sizeof(float));
        t_head += now_s() - t0;
    }
};

// ---------------------------------------------------------------- sampling (product settings) and speculation
struct Dist {  // a distribution on a small support
    std::vector<int> id;
    std::vector<float> p;
    float prob(int t) const {
        for (size_t i = 0; i < id.size(); i++)
            if (id[i] == t) return p[i];
        return 0.f;
    }
    int sample(std::mt19937_64 &rng) const {
        float u = std::uniform_real_distribution<float>(0.f, 1.f)(rng), c = 0.f;
        for (size_t i = 0; i < id.size(); i++) {
            c += p[i];
            if (u < c) return id[i];
        }
        return id.back();
    }
};

struct Sampler {
    static constexpr int EOS = 16384, MARKER = 16385;
    float temp = 0.7f, top_p = 0.95f, freq_pen = 0.1f;
    int top_k = 50, min_tokens = 13;
    std::vector<float> bias, counts, z;
    std::vector<int> order;
    std::mt19937_64 rng{1234};

    explicit Sampler(int n) : bias(n, 0.f), counts(n, 0.f), z(n), order(n) {
        static const int sil[] = {3716, 12725, 3974, 4299, 10309, 5995, 6144, 15170, 13601, 398,
                                  7362, 17, 3710, 1531, 1384, 12293, 5169, 4544};
        bias[EOS] = -0.8f;
        for (int t : sil) bias[t] = -0.2f;
    }
    // softmax(z / temp) on the k largest entries of z
    void top_softmax(const float *zz, int n, int k, float t, Dist &d) {
        for (int i = 0; i < n; i++) order[i] = i;
        k = std::min(k, n);
        std::nth_element(order.begin(), order.begin() + k, order.begin() + n, [&](int a, int b) { return zz[a] > zz[b]; });
        d.id.assign(order.begin(), order.begin() + k);
        d.p.resize(k);
        float mx = -INFINITY, sum = 0.f;
        for (int i = 0; i < k; i++) mx = std::max(mx, zz[d.id[i]]);
        for (int i = 0; i < k; i++) { d.p[i] = std::exp((zz[d.id[i]] - mx) / t); sum += d.p[i]; }
        for (int i = 0; i < k; i++) d.p[i] /= sum;
    }
    // The product sampling distribution: bias, frequency penalty, min_tokens, temperature, top-k, top-p (vLLM order).
    void target(const float *logits, int n_generated, Dist &d) {
        const int n = (int)bias.size();
        for (int i = 0; i < n; i++) z[i] = logits[i] + bias[i] - freq_pen * counts[i];
        if (n_generated < min_tokens) z[EOS] = z[MARKER] = -INFINITY;
        top_softmax(z.data(), n, top_k, temp, d);
        std::vector<int> ord(d.id.size());
        for (size_t i = 0; i < ord.size(); i++) ord[i] = (int)i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return d.p[a] < d.p[b]; });  // ascending
        float c = 0.f, keep = 0.f;
        std::vector<char> drop(ord.size(), 0);
        for (size_t i = 0; i + 1 < ord.size(); i++) {
            c += d.p[ord[i]];
            if (c <= 1.f - top_p) drop[ord[i]] = 1;
        }
        Dist o;
        for (size_t i = 0; i < d.id.size(); i++)
            if (!drop[i]) { o.id.push_back(d.id[i]); o.p.push_back(d.p[i]); keep += d.p[i]; }
        for (auto &v : o.p) v /= keep;
        d = o;
    }
    // Speculative sampling: guess g drawn from q; accept with min(1, p(g) / q(g)), else draw from max(0, p - q).
    // Returns the token (distributed as p) and whether the guess was accepted.
    int accept_or_resample(const Dist &p, const Dist &q, int g, bool &accepted) {
        const float pg = p.prob(g), qg = q.prob(g);
        const float u = std::uniform_real_distribution<float>(0.f, 1.f)(rng);
        accepted = u * qg < pg;
        if (accepted) return g;
        Dist r;
        float sum = 0.f;
        for (size_t i = 0; i < p.id.size(); i++) {
            const float v = std::max(0.f, p.p[i] - q.prob(p.id[i]));
            if (v > 0.f) { r.id.push_back(p.id[i]); r.p.push_back(v); sum += v; }
        }
        if (r.id.empty()) return p.sample(rng);
        for (auto &v : r.p) v /= sum;
        return r.sample(rng);
    }
    static float overlap(const Dist &p, const Dist &q) {
        float s = 0.f;
        for (size_t i = 0; i < p.id.size(); i++) s += std::min(p.p[i], q.prob(p.id[i]));
        return s;
    }
};

// ---------------------------------------------------------------- placement (self-measurement)
#include "placement.h"

// ---------------------------------------------------------------- main
#ifndef TT_NO_MAIN
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.bin calls.bin [out.bin] [options]\n", argv[0]);
        return 1;
    }
    const char *out_path = nullptr;
    int threads = 1;
    std::vector<int> cpus;
    Options opt;
    cpu_defaults(opt);
    int64_t call0 = 0, call1 = 1 << 30, max_steps = 1 << 30, max_len = 2048;
    bool membench = false, selftest = false;
    const char *head_path = nullptr, *embed_path = nullptr;
    int64_t gen = 0;  // free-running generation of up to this many tokens per call (needs --embed)
    int spec = 0;     // 1: speculative decoding with the draft head (--head)
    int64_t progress = 0, prefill_batch = 8;
    double pace = 0;
    std::string sw_name;
    std::vector<double> sw_vals, sw_ms, sw_gemv, sw_attn, sw_kept, sw_rows;
    std::vector<int64_t> sw_cnt;
    int64_t sw_every = 40, dec_count = 0;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--threads") threads = atoi(val().c_str());
        else if (a == "--cpus") {
            const std::string v = val();
            size_t p = 0;
            while (p < v.size()) { cpus.push_back(atoi(v.c_str() + p)); p = v.find(',', p); if (p == std::string::npos) break; p++; }
        } else if (a == "--act") opt.act_bits = atoi(val().c_str());
        else if (a == "--kernel") { const std::string k = val(); if (!kernel_option(opt, k)) { fprintf(stderr, "unknown --kernel %s (scalar neon mm avx2 avxvnni avx512)\n", k.c_str()); return 1; } }
        else if (a == "--usdot") opt.usdot = atoi(val().c_str()) != 0;
        else if (a == "--calls") { const std::string v = val(); call0 = atoll(v.c_str()); call1 = atoll(v.c_str() + v.find(':') + 1); }
        else if (a == "--max-steps") max_steps = atoll(val().c_str());
        else if (a == "--chunk") opt.chunk = atoll(val().c_str());
        else if (a == "--max-len") max_len = atoll(val().c_str());
        else if (a == "--membench") membench = true;
        else if (a == "--spec-selftest") selftest = true;
        else if (a == "--head") { head_path = argv[i + 1]; i++; }
        else if (a == "--embed") { embed_path = argv[i + 1]; i++; }
        else if (a == "--gen") gen = atoll(val().c_str());
        else if (a == "--spec") spec = atoi(val().c_str());
        else if (a == "--kv-sim8") opt.kv_sim8 = atoi(val().c_str());
        else if (a == "--progress") progress = atoll(val().c_str());
        else if (a == "--pace") { pace = atof(val().c_str()); g_spin_s = 2e-4; }
        else if (a == "--vskip") opt.vskip = (float)atof(val().c_str());
        else if (a == "--coarse") opt.coarse = true;
        else if (a == "--v8") opt.v8 = atoi(val().c_str()) != 0;
        else if (a == "--fml") opt.fml = atoi(val().c_str()) != 0;
        else if (a == "--act-stats") opt.act_stats = true;
        else if (a == "--head2") opt.head2 = atoll(val().c_str());
        else if (a == "--head2-check") opt.head2_check = true;
        else if (a == "--mlp-drop") opt.mlp_drop = (float)atof(val().c_str());
        else if (a == "--sweep-every") sw_every = atoll(val().c_str());
        else if (a == "--sweep") {  // name=v1,v2,...  (pf, active, chunk, vskip)
            const std::string v = val();
            const size_t eq = v.find('=');
            sw_name = v.substr(0, eq);
            for (size_t q = eq + 1; q < v.size();) {
                sw_vals.push_back(atof(v.c_str() + q));
                q = v.find(',', q);
                if (q == std::string::npos) break;
                q++;
            }
            if (sw_name == "head2" || sw_name == "cfg") opt.head2_build = true;
            if (sw_name == "attn" || sw_name == "v8" || sw_name == "cfg") opt.keep_v16 = true;
            sw_ms.assign(sw_vals.size(), 0); sw_gemv = sw_attn = sw_kept = sw_rows = sw_ms;
            sw_cnt.assign(sw_vals.size(), 0);
        }
        else if (a == "--prefill-batch") prefill_batch = std::max<int64_t>(1, std::min<int64_t>(MB, atoll(val().c_str())));
#ifdef __aarch64__
        else if (a == "--pf") g_pf = atoi(val().c_str());
        else if (a == "--apf") g_apf = atoi(val().c_str());
#endif
        else if (a[0] != '-') out_path = argv[i];
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }

    cpu_resolve(opt);
    double t0 = now_s();
    File f;
    if (!f.open(argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    Pool pool;
    pool.start(threads, cpus);
    Model m;
    m.pool = &pool;
    m.opt = opt;
    m.load(f, max_len);
    const size_t packed = opt.neon ? m.pack_all() : 0;
    fprintf(stderr, "[load] %lld layers, hidden %lld, packed %zu MiB, %.1f s, threads %d, act int%d, %s kernels\n",
            (long long)m.NL, (long long)m.H, packed >> 20, now_s() - t0, threads, opt.act_bits, kernel_name(opt).c_str());

    if (membench) {  // read every packed weight byte once per pass with the same pool and chunking
#ifdef __aarch64__
        std::vector<std::pair<const uint8_t *, size_t>> blocks;
        size_t bytes = 0;
        auto add = [&](const Lin &L) { blocks.push_back({L.packed, L.packed_bytes()}); bytes += L.packed_bytes(); };
        for (auto &L : m.layers) { add(L.qkv); add(L.o); add(L.gate_up); add(L.down); }
        add(m.fc1);
        add(m.fc2);
        std::atomic<uint64_t> sink{0};
        auto pass = [&](int pfd) {
            const double tb = now_s();
            for (auto &b : blocks) {
                const int64_t CH = 64 << 10;
                pool.run((int64_t)(b.second / CH), 1, [&](int64_t c0, int64_t c1) {
                    uint8x16_t acc = vdupq_n_u8(0);
                    const uint8_t *p = b.first + c0 * CH, *e = b.first + c1 * CH;
                    for (; p < e; p += 64) {
                        if (pfd) __builtin_prefetch(p + pfd);
                        acc = veorq_u8(acc, vld1q_u8(p));
                        acc = veorq_u8(acc, vld1q_u8(p + 16));
                        acc = veorq_u8(acc, vld1q_u8(p + 32));
                        acc = veorq_u8(acc, vld1q_u8(p + 48));
                    }
                    sink.fetch_add(vgetq_lane_u8(acc, 0));
                });
            }
            return now_s() - tb;
        };
        std::vector<std::pair<int, int>> cfgs;  // (threads, prefetch distance)
        for (int a = 1; a <= threads; a++) cfgs.push_back({a, 0});
        for (int d : {512, 2048, 8192}) cfgs.push_back({threads, d});
        std::vector<double> best(cfgs.size(), 1e9);
        for (int round = 0; round < 3; round++)
            for (size_t k = 0; k < cfgs.size(); k++) {
                pool.active.store(cfgs[k].first);
                for (int rep = 0; rep < 2; rep++) best[k] = std::min(best[k], pass(cfgs[k].second));
            }
        for (size_t k = 0; k < cfgs.size(); k++)
            printf("MEMBENCH threads=%d pf=%d bytes_mib=%zu best_ms=%.2f gb_s=%.2f\n", cfgs[k].first, cfgs[k].second,
                   bytes >> 20, best[k] * 1e3, bytes / best[k] / 1e9);
#endif
        return 0;
    }
    if (gen > 0) m.opt.head2_mask = true;
    if (selftest) {  // accept_or_resample must reproduce p whatever q is
        Sampler sp(16386);
        Dist p, q;
        p.id = {1, 2, 3, 4, 5}; p.p = {0.4f, 0.3f, 0.15f, 0.1f, 0.05f};
        q.id = {2, 1, 7, 5}; q.p = {0.5f, 0.2f, 0.2f, 0.1f};
        std::map<int, int> hist;
        int acc = 0;
        const int N = 2000000;
        for (int i = 0; i < N; i++) { bool a; hist[sp.accept_or_resample(p, q, q.sample(sp.rng), a)]++; acc += a; }
        double worst = 0;
        for (size_t i = 0; i < p.id.size(); i++) worst = std::max(worst, std::fabs(hist[p.id[i]] / (double)N - p.p[i]));
        printf("SELFTEST max |freq - p| = %.5f, acceptance %.4f (sum min = %.4f)\n", worst, acc / (double)N,
               Sampler::overlap(p, q));
        return 0;
    }
    File fhead, fembed;
    if (embed_path && !fembed.open(embed_path)) { fprintf(stderr, "cannot read %s\n", embed_path); return 2; }
    if (head_path) {
        if (!embed_path || !fhead.open(head_path)) { fprintf(stderr, "--head needs --embed and a readable file\n"); return 2; }
        m.load_draft(fhead, fembed);
    } else if (embed_path) {
        m.embed16 = (const uint16_t *)fembed.get("embed").p;
    }
    FILE *cf = fopen(argv[2], "rb");
    char magic[8];
    uint32_t n_calls, hidden;
    if (!cf || fread(magic, 1, 8, cf) != 8 || memcmp(magic, "TTCL0001", 8) || fread(&n_calls, 4, 1, cf) != 1 ||
        fread(&hidden, 4, 1, cf) != 1 || hidden != m.H) {
        fprintf(stderr, "bad calls file\n");
        return 2;
    }
    FILE *of = out_path ? fopen(out_path, "wb") : nullptr;
    std::vector<float> logits(m.n_local), emb, pos;
    const double t_start = now_s();
    double g_time[2] = {0, 0}, g_exp = 0, g_part[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    int64_t g_made[2] = {0, 0}, g_pass[2] = {0, 0}, g_tok = 0, g_att = 0, g_acc = 0;
    double slot = t_start, busy_win = 0;
    int64_t late_win = 0;
    double all_dec = 0;
    int64_t all_steps = 0;
    for (uint32_t c = 0; c < n_calls; c++) {
        uint32_t T, n;
        if (fread(&T, 4, 1, cf) != 1 || fread(&n, 4, 1, cf) != 1) break;
        if ((int64_t)c < call0 || (int64_t)c >= call1) {
            fseek(cf, (long)T * 4 + (long)T * 4 + (long)T * m.H * 4, SEEK_CUR);
            continue;
        }
        fseek(cf, (long)T * 4, SEEK_CUR);  // token ids
        pos.resize(T);
        emb.resize((size_t)T * m.H);
        if (fread(pos.data(), 4, T, cf) != T || fread(emb.data(), 4, (size_t)T * m.H, cf) != (size_t)T * m.H) break;
        if (gen > 0) {
            // Free-running generation after the prompt with the product sampler; with --spec (or --sweep spec=0,1)
            // every pass also carries a draft-head guess of the following token.
            Sampler sp((int)m.n_local);
            sp.rng.seed(1000 + c);
            std::vector<float> rows(2 * m.H), lg(m.n_local);
            float ps[2];
            for (int64_t i = 0; i + 1 < (int64_t)n;) {
                const int M = (int)std::min<int64_t>(prefill_batch, (int64_t)n - 1 - i);
                m.step(emb.data() + (size_t)i * m.H, pos.data() + i, i, M);
                i += M;
            }
            m.step(emb.data() + (size_t)(n - 1) * m.H, pos.data() + n - 1, n - 1, 1);
            m.head(lg.data());
            Dist pd, pd2, qd;
            sp.target(lg.data(), 0, pd);
            std::vector<int> out_tok;
            int cur = pd.sample(sp.rng);
            out_tok.push_back(cur);
            sp.counts[cur] += 1;
            std::vector<float> hcur(m.hid, m.hid + m.H);
            auto stop = [&](int t) { return t == Sampler::EOS || t == Sampler::MARKER; };
            while (!stop(cur) && (int64_t)out_tok.size() < gen && (int64_t)n + (int64_t)out_tok.size() + 2 < m.S) {
                int mode = spec;
                if (sw_name == "spec") mode = (int)sw_vals[(g_tok / sw_every) % (int64_t)sw_vals.size()];
                if (!m.has_draft) mode = 0;
                const double ti = now_s(), c0[4] = {m.t_gemv, m.t_attn, m.t_head, m.t_draft};
                const int64_t before = (int64_t)out_tok.size();
                const int64_t t0i = (int64_t)n + before - 1;  // cache row of cur
                int guess = -1;
                m.embed_row(cur, rows.data());
                ps[0] = (float)(t0i + 25);
                if (mode) {
                    sp.top_softmax(m.draft(hcur.data(), cur), (int)m.n_local, 50, 1.0f, qd);
                    guess = qd.sample(sp.rng);
                    m.embed_row(guess, rows.data() + m.H);
                    ps[1] = (float)(t0i + 26);
                }
                m.step(rows.data(), ps, t0i, mode ? 2 : 1);
                m.head(lg.data(), m.X.data());
                sp.target(lg.data(), (int)before, pd);
                if (mode) {
                    bool ok;
                    g_exp += Sampler::overlap(pd, qd);
                    const int t1 = sp.accept_or_resample(pd, qd, guess, ok);
                    g_att++;
                    g_acc += ok;
                    out_tok.push_back(t1);
                    sp.counts[t1] += 1;
                    cur = t1;
                    if (ok && !stop(t1)) {
                        m.head(lg.data(), m.X.data() + m.H);
                        sp.target(lg.data(), (int)before + 1, pd2);
                        cur = pd2.sample(sp.rng);
                        out_tok.push_back(cur);
                        sp.counts[cur] += 1;
                        hcur.assign(m.X.data() + m.H, m.X.data() + 2 * m.H);
                    } else {
                        hcur.assign(m.X.data(), m.X.data() + m.H);
                    }
                } else {
                    cur = pd.sample(sp.rng);
                    out_tok.push_back(cur);
                    sp.counts[cur] += 1;
                    hcur.assign(m.X.data(), m.X.data() + m.H);
                }
                const int64_t made = (int64_t)out_tok.size() - before;
                if (g_tok % sw_every >= 4 || sw_name != "spec") {  // skip the first tokens after a mode switch
                    g_time[mode] += now_s() - ti;
                    g_made[mode] += made;
                    g_pass[mode]++;
                    const double c1[4] = {m.t_gemv, m.t_attn, m.t_head, m.t_draft};
                    for (int k = 0; k < 4; k++) g_part[mode][k] += c1[k] - c0[k];
                }
                g_tok += made;
            }
            printf("GEN call=%u prompt=%u tokens=%zu last=%d\n", c, n, out_tok.size(), out_tok.back());
            if (of) {
                const uint32_t k = (uint32_t)out_tok.size();
                fwrite(&k, 4, 1, of);
                fwrite(out_tok.data(), 4, k, of);
            }
            fflush(stdout);
            continue;
        }
        const int64_t steps = std::min<int64_t>(T - n + 1, max_steps);
        const int64_t Tn = n - 1 + steps;
        if (Tn > m.S) { fprintf(stderr, "call %u needs %lld cache rows\n", c, (long long)Tn); return 2; }
        if (of) { const uint32_t rows = (uint32_t)steps; fwrite(&rows, 4, 1, of); }
        m.t_gemv = m.t_attn = m.t_head = m.t_quant = 0;
        double tp = now_s(), td = 0, t_win = tp, attn_win = 0;
        int64_t done_win = 0;
        busy_win = 0;
        late_win = 0;
        int64_t done = 0;
        for (int64_t i = 0; i < Tn;) {
            if (i == (int64_t)n) {  // prompt done (its last token's logits included)
                td = now_s();
                m.t_gemv = m.t_attn = m.t_head = m.t_quant = 0;
                attn_win = 0;
            }
            // prompt tokens before the last one need no logits: several per pass over the weights
            const int M = i < (int64_t)n - 1 ? (int)std::min<int64_t>(prefill_batch, (int64_t)n - 1 - i) : 1;
            int bucket = -1;
            if (!sw_vals.empty() && i >= (int64_t)n) {  // decode token: setting sw_name cycles every sw_every tokens
                bucket = (int)((dec_count / sw_every) % (int64_t)sw_vals.size());
                const double v = sw_vals[bucket];
                if (sw_name == "active") pool.active.store((int)v);
                else if (sw_name == "chunk") m.opt.chunk = (int64_t)v;
                else if (sw_name == "little") pool.slow_on.store(v != 0);
                else if (sw_name == "ldiv") pool.slow_div.store((int)v);
                else if (sw_name == "head2") m.opt.head2 = (int64_t)v;
                else if (sw_name == "cfg") {  // 0: this afternoon's engine; 1: + new attention, head, no prefetch
                    m.opt.v8 = m.opt.fml = v != 0;
                    m.opt.head2 = v != 0 ? 512 : 0;
#ifdef __aarch64__
                    g_pf = v != 0 ? 0 : 1152;
#endif
                }
                else if (sw_name == "vskip") m.opt.vskip = (float)v;
                else if (sw_name == "coarse") m.opt.coarse = v != 0;
                else if (sw_name == "v8") m.opt.v8 = v != 0;
                else if (sw_name == "fml") m.opt.fml = v != 0;
                else if (sw_name == "attn") { m.opt.v8 = v != 0; m.opt.fml = v != 0; }  // 0: fp16 values + fp32 scores
#ifdef __aarch64__
                else if (sw_name == "pf") g_pf = (int)v;
                else if (sw_name == "apf") g_apf = (int)v;
#endif
                if (dec_count % sw_every < 3) bucket = -1;  // settle after a switch
                dec_count++;
            }
            const double tw = now_s(), g0 = m.t_gemv, a0 = m.t_attn;
            const int64_t k0 = m.kept.load(), r0 = m.v_rows;
            m.step(emb.data() + (size_t)i * m.H, pos.data() + i, i, M);
            i += M;
            if (i >= (int64_t)n) {
                m.head(logits.data());
                if (of) fwrite(logits.data(), 4, m.n_local, of);
            }
            if (bucket >= 0) {
                sw_ms[bucket] += now_s() - tw;
                sw_gemv[bucket] += m.t_gemv - g0;
                sw_attn[bucket] += m.t_attn - a0;
                sw_kept[bucket] += (double)(m.kept.load() - k0);
                sw_rows[bucket] += (double)(m.v_rows - r0);
                sw_cnt[bucket]++;
            }
            if (pace > 0) {  // fixed token rate: sleep until the next slot; a late token starts the next at once
                const double tn = now_s();
                busy_win += tn - tw;
                slot += 1.0 / pace;
                if (tn < slot) usleep((useconds_t)((slot - tn) * 1e6));
                else { late_win++; if (tn - slot > 0.25) slot = tn; }
            }
            if (progress > 0 && i / progress != done / progress) {
                const double tn = now_s();
                printf("PROGRESS call=%u token=%lld %s tok_s=%.2f attn_ms=%.2f elapsed=%.1f busy_ms=%.1f late=%lld\n", c,
                       (long long)i, i <= (int64_t)n ? "prefill" : "decode", (i - done_win) / (tn - t_win),
                       1e3 * (m.t_attn - attn_win) / (i - done_win), tn - t_start,
                       1e3 * busy_win / (i - done_win), (long long)late_win);
                busy_win = 0;
                late_win = 0;
                fflush(stdout);
                t_win = tn;
                attn_win = m.t_attn;
                done_win = i;
            }
            done = i;
        }
        const double te = now_s();
        const int64_t dsteps = Tn - n;
        if (td == 0) td = te;
        const double dec = te - td;
        all_dec += dec;
        all_steps += dsteps;
        printf("RESULT call=%u prompt=%u prefill_s=%.2f prefill_tok_s=%.1f decode_steps=%lld decode_tok_s=%.2f "
               "ms_tok=%.2f gemv_ms=%.2f quant_ms=%.2f attn_ms=%.2f head_ms=%.2f\n",
               c, n, td - tp, n / std::max(1e-9, td - tp), (long long)dsteps, dsteps / std::max(1e-9, dec),
               1e3 * dec / std::max<int64_t>(1, dsteps), 1e3 * (m.t_gemv - 0) / std::max<int64_t>(1, dsteps),
               1e3 * m.t_quant / std::max<int64_t>(1, dsteps), 1e3 * m.t_attn / std::max<int64_t>(1, dsteps),
               1e3 * m.t_head / std::max<int64_t>(1, dsteps));
        fflush(stdout);
    }
    if (of) fclose(of);
    for (size_t k = 0; k < sw_vals.size(); k++)
        printf("SWEEP %s=%g n=%lld ms_tok=%.2f gemv_ms=%.2f attn_ms=%.2f v_rows_read=%.3f\n", sw_name.c_str(), sw_vals[k],
               (long long)sw_cnt[k], 1e3 * sw_ms[k] / std::max<int64_t>(1, sw_cnt[k]),
               1e3 * sw_gemv[k] / std::max<int64_t>(1, sw_cnt[k]), 1e3 * sw_attn[k] / std::max<int64_t>(1, sw_cnt[k]),
               sw_rows[k] > 0 ? sw_kept[k] / sw_rows[k] : 1.0);
    if (m.st_n > 0) {
        printf("ACTSTATS fraction of MLP units below 1e-1..1e-5 of the row maximum: |silu(gate)|");
        for (int b = 0; b < 5; b++) printf(" %.3f", m.st_gate[b] / m.st_n);
        printf("  |silu(gate) * up|");
        for (int b = 0; b < 5; b++) printf(" %.3f", m.st_prod[b] / m.st_n);
        printf("\n");
    }
    if (m.st_dn > 0) printf("MLPDROP threshold=%g dropped=%.3f\n", m.opt.mlp_drop, m.st_drop / m.st_dn);
    if (m.h2_steps > 0)
        printf("HEAD2 n=%lld steps=%lld exact_rows_per_step=%.0f steps_missing_a_top50_token=%lld\n", (long long)m.opt.head2,
               (long long)m.h2_steps, (double)m.h2_rows / m.h2_steps, (long long)m.h2_miss);
    if (gen > 0) {
        for (int k = 0; k < 2; k++)
            if (g_pass[k])
                printf("GENMODE spec=%d tokens=%lld passes=%lld seconds=%.2f tok_s=%.2f ms_per_pass=%.2f "
                       "(weights+head gemv %.2f, attention %.2f, of which head total %.2f, draft %.2f)\n", k,
                       (long long)g_made[k], (long long)g_pass[k], g_time[k], g_made[k] / g_time[k],
                       1e3 * g_time[k] / g_pass[k], 1e3 * g_part[k][0] / g_pass[k], 1e3 * g_part[k][1] / g_pass[k],
                       1e3 * g_part[k][2] / g_pass[k], 1e3 * g_part[k][3] / g_pass[k]);
        if (g_att)
            printf("SPEC attempts=%lld accepted=%.4f expected(sum min)=%.4f draft_ms_per_pass=%.2f\n", (long long)g_att,
                   g_acc / (double)g_att, g_exp / g_att, 1e3 * m.t_draft / g_att);
        if (g_pass[0] && g_pass[1])
            printf("SPEEDUP %.3f\n", (g_made[1] / g_time[1]) / (g_made[0] / g_time[0]));
    }
    printf("ATTN scores_s=%.2f softmax_s=%.2f values_s=%.2f total_s=%.2f\n", m.t_a_scores, m.t_a_soft, m.t_a_vals,
           m.t_a_scores + m.t_a_soft + m.t_a_vals);
    printf("TOTAL decode_steps=%lld decode_tok_s=%.2f\n", (long long)all_steps, all_steps / std::max(1e-9, all_dec));
    return 0;
}
#endif  // TT_NO_MAIN
