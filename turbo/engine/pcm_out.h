// The tail of Turbo's stream path on the 24 kHz PCM of the decoder, the same as the server's:
// the lead trim (tontaube/direct/stream.py _LeadTrim, stream_lead_trim.py), the end
// fade (dualcodec_utils.end_fade), the output headroom (tontaube/inference.py) and a WAV writer for the CLI.
// Order in a stream: decode -> end fade (last piece) -> lead trim -> headroom gain (-> later: the upsampler goes
// between fade / trim and the headroom; the trim must come first).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static const int RATE = 24000;
static const double DEFAULT_HEADROOM_DB = 3.6, DEFAULT_FADE_MS = 15.0;
static const int DEFAULT_LEAD_MS = 5;   // STREAM_MODEL_LEAD_MS; < 0: no trim

// ---------------------------------------------------------------- the server's lead trim (tontaube/stream_lead_trim.py, tontaube/direct/stream.py)
// stream_lead_cut: 20 ms frames, 10 ms hop, the first frame with RMS >= -50 dBFS; the cut is that frame's start minus the padding,
// rounded down to the grid. 0 when the chunk is shorter than a frame or has no sound.
static int64_t stream_lead_cut(const float *x, int64_t n, double padding_ms, int64_t grid, double thr_db = -50.0, int64_t *first_frame = nullptr) {
    if (padding_ms < 0 || n == 0) return 0;
    const int64_t FR = 480, HP = 240;  // round(24000 * 0.02), round(24000 * 0.01)
    if (n < FR) return 0;
    const double thr = std::pow(10.0, thr_db / 20.0);
    for (int64_t f = 0; f * HP + FR <= n; f++) {
        double s = 0;
        for (int64_t i = 0; i < FR; i++) s += (double)x[f * HP + i] * x[f * HP + i];
        if (std::sqrt(s / FR) >= thr) {
            if (first_frame) *first_frame = f;
            const int64_t pad = (int64_t)std::llround(RATE * padding_ms / 1000.0);
            const int64_t start = std::max<int64_t>(0, f * HP - pad);
            return start / grid * grid;
        }
    }
    return 0;
}
static bool has_sound(const float *x, int64_t n) {  // active_fraction(audio) > 0 at -50 dBFS
    const int64_t FR = 480, HP = 240;
    if (n < FR) return false;
    const double thr = std::pow(10.0, -50.0 / 20.0);
    for (int64_t f = 0; f * HP + FR <= n; f++) {
        double s = 0;
        for (int64_t i = 0; i < FR; i++) s += (double)x[f * HP + i] * x[f * HP + i];
        if (std::sqrt(s / FR) >= thr) return true;
    }
    return false;
}
// _LeadTrim(padding_ms): the stream starts padding_ms before its first sound; up to PREROLL_MS (20) the silence waits for the sound
struct LeadTrim {
    bool done = true;
    std::vector<float> held;
    int64_t sent = 0, budget = 0, preroll = 0, keep = 0;
    void reset(int padding_ms) {  // < 0: off
        done = padding_ms < 0;
        held.clear(); sent = 0;
        if (done) return;
        const int64_t padding = (int64_t)std::llround(RATE * padding_ms / 1000.0);
        preroll = std::min<int64_t>(padding, (int64_t)std::llround(RATE * 0.020));
        budget = padding - preroll;
        keep = preroll + (int64_t)std::llround(RATE * 0.02);
    }
    // out: what to send now (may be empty)
    void push(const float *x, int64_t n, std::vector<float> &out) {
        out.clear();
        if (done) { out.assign(x, x + n); return; }
        held.insert(held.end(), x, x + n);
        if (has_sound(held.data(), (int64_t)held.size())) {
            done = true;
            const double allowed = 1000.0 * (budget + preroll) / RATE;
            const int64_t cut = stream_lead_cut(held.data(), (int64_t)held.size(), allowed, 1);
            out.assign(held.begin() + cut, held.end());
            held.clear();
            return;
        }
        const int64_t nn = std::min<int64_t>(budget, std::max<int64_t>(0, (int64_t)held.size() - keep));
        out.assign(held.begin(), held.begin() + nn);
        held.erase(held.begin(), held.begin() + nn);
        budget -= nn;
        sent += nn;
        if (!budget && (int64_t)held.size() > keep) held.erase(held.begin(), held.end() - keep);
    }
    void flush(std::vector<float> &out) { out.swap(held); held.clear(); done = true; }
};
// dualcodec_utils.end_fade: raised-cosine fade-out over the last fade_ms (the last sample becomes 0)
static void end_fade(float *x, int64_t n, double fade_ms) {
    const int64_t m = std::min<int64_t>(n, (int64_t)std::llround(fade_ms * RATE / 1000.0));
    for (int64_t k = 1; k <= m; k++) x[n - m + k - 1] *= (float)(0.5 * (1.0 + std::cos(M_PI * (double)k / (double)m)));
}

struct WavOut {
    static void write(const std::string &path, const std::vector<float> &x) {
        FILE *f = fopen(path.c_str(), "wb");
        if (!f) return;
        const uint32_t n = (uint32_t)x.size() * 2, sr = RATE, br = RATE * 2, fmtlen = 16, riff = 36 + n;
        const uint16_t pcm = 1, ch = 1, ba = 2, bits = 16;
        fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f); fwrite(&fmtlen, 4, 1, f);
        fwrite(&pcm, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&sr, 4, 1, f); fwrite(&br, 4, 1, f); fwrite(&ba, 2, 1, f); fwrite(&bits, 2, 1, f);
        fwrite("data", 1, 4, f); fwrite(&n, 4, 1, f);
        std::vector<int16_t> s(x.size());
        for (size_t i = 0; i < x.size(); i++) s[i] = (int16_t)std::lrintf(std::max(-1.f, std::min(1.f, x[i])) * 32767.f);
        fwrite(s.data(), 2, s.size(), f);
        fclose(f);
    }
};
