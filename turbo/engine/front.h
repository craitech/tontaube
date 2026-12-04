// The front end and building blocks of the chain: UTF-8, the front end's table (sanitizer, headers,
// characters), the CB0 model's embedding rows and its sampler; includes the adapter (vvd1.cpp) and through it
// the portable engine (tt_engine.cpp). chain.h (the engine of one utterance) and turbo_run.cpp (the command line)
// build on it.
#pragma once
#define main vvd1_main  // vvd1.cpp's own command line is not used here (its Adapter and helpers are)
#include "vvd1.cpp"
#undef main

#include <unordered_map>

#include "split.h"  // the server's text splitter (several segments per request)

// ---------------------------------------------------------------- UTF-8
static std::vector<uint32_t> utf8_decode(const std::string &s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = (uint8_t)s[i];
        int n = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;
        if (n < 0 || i + n >= s.size() + (n == 0 ? 1 : 0)) { i++; continue; }  // invalid byte: skipped
        uint32_t cp = n == 0 ? c : n == 1 ? (c & 31) : n == 2 ? (c & 15) : (c & 7);
        bool ok = true;
        for (int k = 1; k <= n; k++) {
            const uint8_t d = (uint8_t)s[i + k];
            if ((d >> 6) != 2) { ok = false; break; }
            cp = (cp << 6) | (d & 63);
        }
        if (!ok) { i++; continue; }
        out.push_back(cp);
        i += n + 1;
    }
    return out;
}
static std::string utf8_encode(const std::vector<uint32_t> &v) {
    std::string s;
    for (uint32_t cp : v) {
        if (cp < 0x80) s += (char)cp;
        else if (cp < 0x800) { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
        else if (cp < 0x10000) { s += (char)(0xE0 | (cp >> 12)); s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63)); }
        else { s += (char)(0xF0 | (cp >> 18)); s += (char)(0x80 | ((cp >> 12) & 63)); s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63)); }
    }
    return s;
}

// ---------------------------------------------------------------- the front end's table (export_cb0.py)
struct FrontEnd {
    std::map<std::string, int64_t> id, cfg;
    std::map<std::string, double> samp;
    std::vector<std::pair<int, float>> bias;
    std::vector<int> stops;
    std::map<std::string, std::vector<int32_t>> headers;  // "language tag"
    std::map<std::string, std::vector<int32_t>> headers_fastest;  // the same with the start mode fastest's slider tokens (pause 3)
    std::map<std::string, std::string> alias;
    std::unordered_map<uint32_t, int32_t> char_id;
    std::unordered_map<uint32_t, std::vector<uint32_t>> cmap;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> nfc;

    void parse(const char *p, size_t n) {
        std::string all(p, n);
        size_t a = 0;
        while (a < all.size()) {
            size_t b = all.find('\n', a);
            if (b == std::string::npos) b = all.size();
            std::vector<std::string> f;
            for (size_t i = a; i < b;) {
                size_t j = all.find(' ', i);
                if (j == std::string::npos || j > b) j = b;
                f.push_back(all.substr(i, j - i));
                i = j + 1;
            }
            a = b + 1;
            if (f.empty()) continue;
            const std::string &k = f[0];
            auto I = [&](size_t i) { return (int64_t)atoll(f[i].c_str()); };
            if (k == "id" && f.size() == 3) id[f[1]] = I(2);
            else if (k == "cfg" && f.size() == 3) cfg[f[1]] = I(2);
            else if (k == "sample" && f.size() == 3) samp[f[1]] = atof(f[2].c_str());
            else if (k == "bias" && f.size() == 3) bias.push_back({(int)I(1), (float)atof(f[2].c_str())});
            else if (k == "stop" && f.size() == 2) stops.push_back((int)I(1));
            else if ((k == "header" || k == "header_fastest") && f.size() >= 4) {
                std::vector<int32_t> v;
                for (size_t i = 3; i < f.size(); i++) v.push_back((int32_t)I(i));
                (k == "header" ? headers : headers_fastest)[f[1] + " " + f[2]] = v;
            } else if (k == "alias" && f.size() == 3) alias[f[1]] = f[2];
            else if (k == "char" && f.size() == 3) char_id[(uint32_t)I(1)] = (int32_t)I(2);
            else if (k == "map" && f.size() >= 2) {
                std::vector<uint32_t> v;
                for (size_t i = 2; i < f.size(); i++) v.push_back((uint32_t)I(i));
                cmap[(uint32_t)I(1)] = v;
            } else if (k == "nfc" && f.size() == 4) nfc[{(uint32_t)I(1), (uint32_t)I(2)}] = (uint32_t)I(3);
        }
        for (const char *need : {"pad", "dc", "eos", "gpu_vocab_start"})
            if (!id.count(need)) { fprintf(stderr, "frontend table lacks id %s\n", need); exit(2); }
    }
    int64_t I(const char *k) const { auto it = id.find(k); return it->second; }
    int64_t C(const char *k) const {
        auto it = cfg.find(k);
        if (it == cfg.end()) { fprintf(stderr, "frontend table lacks cfg %s\n", k); exit(2); }
        return it->second;
    }
    double S(const char *k) const {
        auto it = samp.find(k);
        if (it == samp.end()) { fprintf(stderr, "frontend table lacks sample %s\n", k); exit(2); }
        return it->second;
    }

    // tontaube/text.py sanitize_text_for_tts for one chunk: strip_markup, strip_separators, clean_text (NFC + clean_char),
    // whitespace collapse (paragraph / line / space), strip, a final '.' unless the text ends in . ! ? ; : ,
    std::vector<uint32_t> sanitize(const std::vector<uint32_t> &in) const {
        // strip_markup: <|...|>, <<...>>, ||
        std::vector<uint32_t> t;
        for (size_t i = 0; i < in.size();) {
            if (in[i] == '<' && i + 1 < in.size() && in[i + 1] == '|') {
                size_t j = i + 2;
                while (j < in.size() && in[j] != '|') j++;
                if (j + 1 < in.size() && in[j + 1] == '>') { i = j + 2; continue; }
            }
            if (in[i] == '<' && i + 1 < in.size() && in[i + 1] == '<') {
                size_t j = i + 2;
                while (j < in.size() && in[j] != '>') j++;
                if (j + 1 < in.size() && in[j + 1] == '>') { i = j + 2; continue; }
            }
            if (in[i] == '|' && i + 1 < in.size() && in[i + 1] == '|') { i += 2; continue; }
            t.push_back(in[i++]);
        }
        // strip_separators: separator lines removed, 3+ hyphens -> em dash, 3+ of _*=~# (with blanks) -> one space
        auto sym = [](uint32_t c) { return c == '-' || c == '_' || c == '*' || c == '=' || c == '~' || c == '#'; };
        auto blank = [](uint32_t c) { return c == ' ' || c == '\t'; };
        {
            std::vector<uint32_t> o;
            size_t a = 0;
            while (a <= t.size()) {
                size_t b = a;
                while (b < t.size() && t[b] != '\n') b++;
                int nsym = 0;
                bool sep = true;
                for (size_t i = a; i < b; i++) { if (sym(t[i])) nsym++; else if (!blank(t[i])) { sep = false; break; } }
                if (!(sep && nsym >= 3)) o.insert(o.end(), t.begin() + a, t.begin() + b);
                if (b < t.size()) o.push_back('\n');
                a = b + 1;
            }
            t.swap(o);
        }
        {
            std::vector<uint32_t> o;
            for (size_t i = 0; i < t.size();) {
                size_t j = i;
                while (j < t.size() && t[j] == '-') j++;
                if (j - i >= 3) { o.push_back(0x2014); i = j; continue; }
                o.insert(o.end(), t.begin() + i, t.begin() + j);
                if (j > i) { i = j; continue; }
                o.push_back(t[i++]);
            }
            t.swap(o);
        }
        {
            std::vector<uint32_t> o;
            for (size_t i = 0; i < t.size();) {
                size_t j = i;
                int n = 0;
                while (j < t.size() && sym(t[j]) && t[j] != '-') { j++; n++; while (j < t.size() && blank(t[j])) j++; }
                if (n >= 3) { o.push_back(' '); i = j; continue; }
                o.push_back(t[i++]);
            }
            t.swap(o);
        }
        // clean_text: canonical composition of base + combining mark, then the character table
        std::vector<uint32_t> c;
        for (uint32_t cp : t) {
            if (!c.empty() && cp >= 0x300 && cp < 0x370) {
                auto it = nfc.find({c.back(), cp});
                if (it != nfc.end()) { c.back() = it->second; continue; }
            }
            c.push_back(cp);
        }
        std::vector<uint32_t> d;
        for (uint32_t cp : c) {
            if (char_id.count(cp)) d.push_back(cp);
            else {
                auto it = cmap.find(cp);
                if (it != cmap.end()) d.insert(d.end(), it->second.begin(), it->second.end());
            }
        }
        // whitespace: runs of [ \t\n] -> "\n\n" (2+ newlines), "\n" (one), " "
        std::vector<uint32_t> w;
        for (size_t i = 0; i < d.size();) {
            if (d[i] == ' ' || d[i] == '\t' || d[i] == '\n') {
                int nl = 0;
                size_t j = i;
                while (j < d.size() && (d[j] == ' ' || d[j] == '\t' || d[j] == '\n')) nl += d[j++] == '\n';
                if (nl == 0) w.push_back(' ');
                else { w.push_back('\n'); if (nl > 1) w.push_back('\n'); }
                i = j;
            } else w.push_back(d[i++]);
        }
        size_t a = 0, b = w.size();
        while (a < b && (w[a] == ' ' || w[a] == '\n')) a++;
        while (b > a && (w[b - 1] == ' ' || w[b - 1] == '\n')) b--;
        std::vector<uint32_t> out(w.begin() + a, w.begin() + b);
        if (!out.empty()) {
            const uint32_t l = out.back();
            if (!(l == '.' || l == '!' || l == '?' || l == ';' || l == ':' || l == ',')) out.push_back('.');
        }
        return out;
    }
};

// ---------------------------------------------------------------- the CB0 model's embedding rows
struct Embed {
    int64_t H = 0, start = 0;
    const float *text = nullptr;
    const int8_t *audio = nullptr;
    const float *ascale = nullptr;
    int64_t n_audio = 0;
    std::unordered_map<int32_t, int64_t> text_row;
    void load(const File &f, int64_t H_, int64_t start_) {
        H = H_;
        start = start_;
        const Tensor &t = f.get("embed.text"), &ti = f.get("embed.text_ids"), &a = f.get("embed.audio");
        text = (const float *)t.p;
        const int32_t *ids = (const int32_t *)ti.p;
        for (uint64_t i = 0; i < ti.dims[0]; i++) text_row[ids[i]] = (int64_t)i;
        audio = (const int8_t *)a.p;
        n_audio = (int64_t)a.dims[0];
        ascale = (const float *)f.get("embed.audio_scale").p;
        if ((int64_t)t.dims[1] != H || (int64_t)a.dims[1] != H) { fprintf(stderr, "embedding width differs from the model\n"); exit(2); }
    }
    // the server's CpuCodebookModel._embed: text rows (bf16 stored exactly as fp32), audio rows int8 * row scale
    void row(int32_t id, float *out) const {
        if (id < start) {
            auto it = text_row.find(id);
            if (it == text_row.end()) { fprintf(stderr, "token id %d has no text embedding row\n", id); exit(2); }
            memcpy(out, text + it->second * H, H * sizeof(float));
            return;
        }
        const int64_t a = id - start;
        if (a >= n_audio) { fprintf(stderr, "token id %d has no audio embedding row\n", id); exit(2); }
        const int8_t *c = audio + a * H;
        const float s = ascale[a];
        for (int64_t i = 0; i < H; i++) out[i] = (float)c[i] * s;
    }
};

// ---------------------------------------------------------------- CB0 sampling (tontaube/lite/sampling.py, one sequence)
struct Cb0Sampler {
    int n = 0, top_k = 50, min_tokens = 0;
    float temp = 0.7f, top_p = 0.95f, freq_pen = 0.1f;
    std::vector<float> bias, counts, z;
    std::vector<int> stops, cand;
    std::mt19937_64 rng;
    // logit_bias -> stop ids masked while n_generated < min_tokens -> frequency penalty -> temperature -> top-k ->
    // top-p (ascending cumulative mass <= 1 - p dropped, the largest kept) -> sample (exponential race)
    int sample(const float *logits, int n_generated) {
        for (int i = 0; i < n; i++) z[i] = logits[i] + bias[i];
        if (n_generated < min_tokens)
            for (int s : stops) z[s] = -INFINITY;
        if (freq_pen != 0.f)
            for (int i = 0; i < n; i++) z[i] -= freq_pen * counts[i];
        int tok = 0;
        if (temp < 1e-5f) {
            for (int i = 1; i < n; i++) if (z[i] > z[tok]) tok = i;
        } else {
            for (int i = 0; i < n; i++) z[i] /= temp;
            cand.resize(n);
            for (int i = 0; i < n; i++) cand[i] = i;
            int k = top_k <= 0 || top_k >= n ? n : top_k;
            if (k < n) {  // keep every logit >= the k-th largest (ties included, as the server's mask)
                std::nth_element(cand.begin(), cand.begin() + (k - 1), cand.end(), [&](int a, int b) { return z[a] > z[b]; });
                const float kth = z[cand[k - 1]];
                cand.clear();
                for (int i = 0; i < n; i++) if (z[i] >= kth) cand.push_back(i);
            }
            std::sort(cand.begin(), cand.end(), [&](int a, int b) { return z[a] < z[b]; });  // ascending
            const int m = (int)cand.size();
            std::vector<float> p(m);
            float mx = z[cand[m - 1]], sum = 0.f;
            for (int i = 0; i < m; i++) { p[i] = std::exp(z[cand[i]] - mx); sum += p[i]; }
            for (int i = 0; i < m; i++) p[i] /= sum;
            int first = 0;
            if (top_p < 1.f) {
                float c = 0.f;
                for (int i = 0; i < m - 1; i++) { c += p[i]; if (c <= 1.f - top_p) first = i + 1; else break; }
            }
            float s2 = 0.f;
            for (int i = first; i < m; i++) s2 += p[i];
            double best = -1.0;
            tok = cand[m - 1];
            std::uniform_real_distribution<double> U(0.0, 1.0);
            for (int i = first; i < m; i++) {  // argmax p / Exp(1)
                const double q = -std::log1p(-U(rng));
                const double v = (p[i] / s2) / std::max(q, 1e-300);
                if (v > best) { best = v; tok = cand[i]; }
            }
        }
        counts[tok] += 1.f;
        return tok;
    }
};

static std::string read_file(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", p); exit(2); }
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}
