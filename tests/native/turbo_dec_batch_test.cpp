// Time-batched decoder == one latent at a time, bit for bit. turbo_dec_batch_test vv.bin [threads]
// Random latents (deterministic) decoded (a) one per tdec_step, (b) in groups of every size 2..6 and in uneven splits through
// tdec_step_n (the end of a stream: a partial group), (c) with a save / load of the state in the middle of a group sequence.
// Audio and the final state must be identical bytes. Returns 0 on success.
#include "turbo_dec.h"

#include <cstdio>
#include <time.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static bool same(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * sizeof(float));
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s vv.bin [threads]\n", argv[0]); return 2; }
    std::string err;
    TurboDec *d = tdec_create(argv[1], argc > 2 ? atoi(argv[2]) : 2, {}, &err);
    if (!d) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    const int N = 14;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> lat((size_t)N * TDEC_LATENT);
    for (auto &v : lat) v = nd(rng);
    const size_t S = tdec_state_size(d);

    auto run = [&](const std::vector<int> &groups, std::vector<float> *state, int save_after = -1, std::vector<float> *saved = nullptr) {
        std::vector<float> audio((size_t)N * TDEC_HOP);
        tdec_reset(d);
        int t = 0, g = 0;
        while (t < N) {
            const int n = std::min(groups[g++ % groups.size()], N - t);
            if (n == 1) tdec_step(d, lat.data() + (size_t)t * TDEC_LATENT, audio.data() + (size_t)t * TDEC_HOP);
            else tdec_step_n(d, n, lat.data() + (size_t)t * TDEC_LATENT, audio.data() + (size_t)t * TDEC_HOP);
            t += n;
            if (t == save_after && saved) { saved->resize(S); tdec_save(d, saved->data()); }
        }
        state->resize(S);
        tdec_save(d, state->data());
        return audio;
    };
    std::vector<float> ref_state;
    const std::vector<float> ref = run({1}, &ref_state);
    int bad = 0;
    const std::vector<std::vector<int>> splits = {{2}, {3}, {4}, {5}, {6}, {1, 2, 3}, {3, 1, 2}, {1, 5}, {7}, {14}, {2, 3, 1, 4}};
    for (auto &g : splits) {
        std::vector<float> st;
        const std::vector<float> a = run(g, &st);
        const bool ok = same(a, ref) && same(st, ref_state);
        std::string name;
        for (int n : g) name += std::to_string(n) + ",";
        printf("groups %-12s %s\n", name.c_str(), ok ? "identical" : "DIFFERENT");
        bad += !ok;
    }
    {   // save the state after 3 latents (a lead cache), load it into a fresh start, decode the rest in groups of 3
        std::vector<float> st, saved;
        run({1, 2}, &st, 3, &saved);
        std::vector<float> audio((size_t)N * TDEC_HOP);
        tdec_reset(d);
        tdec_load(d, saved.data());
        for (int t = 3; t < N; t += 3) {
            const int n = std::min(3, N - t);
            tdec_step_n(d, n, lat.data() + (size_t)t * TDEC_LATENT, audio.data() + (size_t)t * TDEC_HOP);
        }
        std::vector<float> fin(S);
        tdec_save(d, fin.data());
        const bool ok = !memcmp(audio.data() + 3 * TDEC_HOP, ref.data() + 3 * TDEC_HOP, (size_t)(N - 3) * TDEC_HOP * sizeof(float)) && same(fin, ref_state);
        printf("lead state load + groups of 3: %s\n", ok ? "identical" : "DIFFERENT");
        bad += !ok;
    }
    if (argc > 3 && !strcmp(argv[3], "time")) {   // standalone speed: ms per latent for group sizes 1, 2, 3, 4, 6, 8 (best of 3 rounds), per-stage ms
        for (int g : {1, 2, 3, 4, 6, 8}) {
            std::vector<float> a((size_t)g * TDEC_HOP), l((size_t)g * TDEC_LATENT);
            for (auto &v : l) v = nd(rng);
            double best = 1e9, bst[9] = {0};
            for (int round = 0; round < 3; round++) {
                double st0[9], st1[9];
                int64_t n0 = 0, n1 = 0;
                tdec_reset(d);
                tdec_step_n(d, g, l.data(), a.data());   // warm
                tdec_stage_seconds(d, st0, &n0);
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                const int passes = 60 / g;
                for (int p = 0; p < passes; p++) tdec_step_n(d, g, l.data(), a.data());
                clock_gettime(CLOCK_MONOTONIC, &t1);
                tdec_stage_seconds(d, st1, &n1);
                const double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6) / (passes * g);
                if (ms < best) { best = ms; for (int i = 0; i < 9; i++) bst[i] = (st1[i] - st0[i]) * 1e3 / std::max<int64_t>(1, n1 - n0); }
            }
            printf("group %d: %.1f ms per latent; stages ms/latent:", g, best);
            for (int i = 0; i < 8; i++) printf(" %.1f", bst[i]);
            printf("\n");
        }
    }
    tdec_destroy(d);
    return bad ? 1 : 0;
}
