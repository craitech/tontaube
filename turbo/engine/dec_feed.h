// The decoder thread of one request, shared by turbo_dev (the CLI) and turbo_native (libturbo_cpu), so the batching rule exists once.
//
// The chain pushes latents (push) as it makes them; one thread runs run() and decodes them with tdec_step_n (bit-identical to one
// latent per call, so the grouping changes no sample). The rule: the lead latents of fast / fastest, when their decoder state
// is recorded for the voice cache, are one group that ends exactly at the lead boundary; after that one latent per pass until the
// first sample of the request has left (first audio never waits for a group, and in natural mode the first latents are silence the
// lead trim holds back) and `ramp` more; then `batch` latents per pass, waiting for them (`wait`; wait = false takes whatever is
// queued, which hardly ever batches). The end of the stream decodes what is left (a partial group).
#pragma once
#include "chain.h"
#include "turbo_dec.h"

struct DecFeed {
    TurboDec *dec = nullptr;
    int batch = 3, ramp = 0;
    bool wait = true;
    bool lead_dec = false;       // the decoder state after the lead came from the voice cache: the lead latents are not decoded
    bool record = false;         // record the decoder state after `lead` latents (rec_state)
    bool fast = false;           // fast / fastest: the lead latents are not audible
    int64_t lead = 0;            // LeadSpec.nl
    // results
    std::vector<float> rec_state;
    double busy_s = 0;
    int64_t n_latents = 0, n_passes = 0;

    DecFeed() = default;
    DecFeed(const DecFeed &) = delete;
    DecFeed &operator=(const DecFeed &) = delete;

    void push(const float *raw) {   // from the chain's thread: one raw latent [64]
        Lat l;
        memcpy(l.raw, raw, sizeof l.raw);
        { std::lock_guard<std::mutex> lk(mu_); dq_.push_back(l); }
        cv_.notify_one();
    }
    void finish() {                 // no more latents
        { std::lock_guard<std::mutex> lk(mu_); done_ = true; }
        cv_.notify_one();
    }
    // The thread body. out(const float *x, int64_t n): one decoded piece of TDEC_HOP samples (calls happen on this thread, in order).
    // first_out(): true once the first sample of the request has left (only this thread changes it, inside out()).
    // stopped(): polled before every pass; true drops what is queued and returns.
    template <class Out, class FirstOut, class Stopped>
    void run(Out &&out, FirstOut &&first_out, Stopped &&stopped) {
        const int64_t TB = std::max(1, batch), aud0 = fast ? lead : 0;   // aud0: the first audible latent
        std::vector<float> a24((size_t)TB * TDEC_HOP), lb((size_t)TB * 64);
        int64_t next_t = lead_dec ? lead : 0, after_first = 0;
        auto want = [&]() -> int64_t {
            if (!lead_dec && next_t < aud0) return std::min(TB, aud0 - next_t);
            return !first_out() || after_first < ramp ? 1 : TB;
        };
        for (;;) {
            int64_t n;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return done_ || (int64_t)dq_.size() >= (wait ? want() : 1); });
                if (dq_.empty()) return;    // the end: nothing left
                n = std::min<int64_t>((int64_t)dq_.size(), want());   // a partial group at the end of the stream
                for (int64_t i = 0; i < n; i++) { memcpy(lb.data() + i * 64, dq_.front().raw, 64 * sizeof(float)); dq_.pop_front(); }
            }
            if (stopped()) return;          // cancelled: what is queued is dropped
            const bool had_first = first_out();
            const double tv = now_s();
            tdec_step_n(dec, (int)n, lb.data(), a24.data());
            busy_s += now_s() - tv;
            n_latents += n;
            n_passes++;
            next_t += n;
            if (record && next_t == lead) { rec_state.resize(tdec_state_size(dec)); tdec_save(dec, rec_state.data()); }   // the state after the lead latents
            for (int64_t i = 0; i < n; i++) out(a24.data() + i * TDEC_HOP, (int64_t)TDEC_HOP);
            if (had_first) after_first += n;
        }
    }

private:
    struct Lat { float raw[64]; };
    std::deque<Lat> dq_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool done_ = false;
};
