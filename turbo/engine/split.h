// The server's text splitting for the streaming model, in C++ (tontaube/text.py:
// split_long_text, merge_short_pieces, first_segment_pieces, ends_sentence and the helpers they use; tontaube/main.py
// _split_with_controls for one string: split_long_text, then merge_short_pieces when it made several pieces).
// A line-by-line port on code points (std::u32string), so every index is the Python index. The text it sees has
// been through FrontEnd::sanitize (the server splits sanitized text), so its characters are the front end's table
// (168 characters: ASCII, the Latin-1 letters and symbols, a few typographic marks) plus ' ' and '\n'; the character
// classes below are Python's str.isalpha / isupper / islower / isdigit / isalnum / isspace for exactly these (gated
// against Python on every table character by gate_split.py). No dependencies (the test and the engine include it).
//
// Server settings that apply (tontaube/config.py defaults, no sliders): MAX_TEXT_CHARS_PER_CHUNK 350, NO_SHORT_FINAL_SENTENCE
// on, SPLIT_SENTENCE_CUTS on, MERGE_SHORT_PIECES on (SHORT_PIECE_CHARS 50, MAX_MERGED_PIECE_CHARS 400), digit weight 1 (no
// verbalization), STREAM_MODEL_FIRST_SEGMENT_CHARS 110, _GROWTH 2.0, _FIRST_LOOKAHEAD_CHARS 50.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace tsplit {

typedef std::u32string U;
typedef char32_t C;

// ---------------------------------------------------------------- character classes (Python str methods)
static inline bool is_space(C c) {
    return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}
static inline bool is_upper(C c) { return (c >= 'A' && c <= 'Z') || (c >= 0xc0 && c <= 0xde && c != 0xd7) || c == 0x152 || c == 0x178; }
static inline bool is_lower(C c) {
    return (c >= 'a' && c <= 'z') || c == 0xaa || c == 0xb5 || c == 0xba || (c >= 0xdf && c <= 0xff && c != 0xf7) || c == 0x153;
}
static inline bool is_alpha(C c) { return is_upper(c) || is_lower(c); }
static inline bool is_decimal(C c) { return c >= '0' && c <= '9'; }
static inline bool is_digit(C c) { return is_decimal(c) || c == 0xb2 || c == 0xb3 || c == 0xb9; }       // str.isdigit
static inline bool is_numeric(C c) { return is_digit(c) || (c >= 0xbc && c <= 0xbe); }                  // str.isnumeric
static inline bool is_alnum(C c) { return is_alpha(c) || is_numeric(c); }
// the regex class [^\W\d_]: a word character that is no decimal digit and no underscore
static inline bool is_rw(C c) { return is_alnum(c) && !is_decimal(c) && c != '_'; }

static inline bool all_of(const U &s, bool (*f)(C)) {
    if (s.empty()) return false;
    for (C c : s) if (!f(c)) return false;
    return true;
}
static inline bool str_isalpha(const U &s) { return all_of(s, is_alpha); }
static inline bool str_isdigit(const U &s) { return all_of(s, is_digit); }
static inline bool str_islower(const U &s) {  // some cased character, none upper
    bool cased = false;
    for (C c : s) { if (is_upper(c)) return false; if (is_lower(c)) cased = true; }
    return cased;
}
static inline bool has_alnum(const U &s) { for (C c : s) if (is_alnum(c)) return true; return false; }

static inline U sub(const U &s, int64_t a, int64_t b) {  // s[a:b] for 0 <= a, b clipped
    const int64_t n = (int64_t)s.size();
    if (b > n) b = n;
    if (a < 0) a = 0;
    return a >= b ? U() : s.substr((size_t)a, (size_t)(b - a));
}
static inline U tail(const U &s, int64_t a) { return sub(s, a, (int64_t)s.size()); }
static inline U strip(const U &s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) a++;
    while (b > a && is_space(s[b - 1])) b--;
    return s.substr(a, b - a);
}
static inline U rstrip(const U &s) {
    size_t b = s.size();
    while (b > 0 && is_space(s[b - 1])) b--;
    return s.substr(0, b);
}
static inline U lstrip(const U &s) {
    size_t a = 0;
    while (a < s.size() && is_space(s[a])) a++;
    return s.substr(a);
}
static inline bool in_set(const U &set, C c) { return set.find(c) != U::npos; }
static inline U lstrip_set(const U &s, const U &set) {
    size_t a = 0;
    while (a < s.size() && in_set(set, s[a])) a++;
    return s.substr(a);
}
static inline U rstrip_set(const U &s, const U &set) {
    size_t b = s.size();
    while (b > 0 && in_set(set, s[b - 1])) b--;
    return s.substr(0, b);
}
// str.rfind(ch, start, end): the last index of ch in s[start:end), or -1
static inline int64_t rfind(const U &s, C ch, int64_t start, int64_t end) {
    end = std::min<int64_t>(end, (int64_t)s.size());
    start = std::max<int64_t>(start, 0);
    for (int64_t i = end - 1; i >= start; i--) if (s[(size_t)i] == ch) return i;
    return -1;
}
static inline int64_t find(const U &s, C ch, int64_t start) {
    for (int64_t i = std::max<int64_t>(start, 0); i < (int64_t)s.size(); i++) if (s[(size_t)i] == ch) return i;
    return -1;
}
// max(text.rfind(char, 0, stop) for char in " \t\n")
static inline int64_t last_ws(const U &t, int64_t stop) {
    return std::max({rfind(t, ' ', 0, stop), rfind(t, '\t', 0, stop), rfind(t, '\n', 0, stop)});
}
static inline int64_t count_words(const U &text) {  // _word_count: whitespace tokens with a letter or digit
    int64_t n = 0;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && is_space(text[i])) i++;
        bool any = false, tok = false;
        while (i < text.size() && !is_space(text[i])) { any |= is_alnum(text[i]); tok = true; i++; }
        if (tok && any) n++;
    }
    return n;
}
// str.lower() compared with the ASCII word lists: false when the word has a non-ASCII character (never in a list)
static inline bool ascii_lower(const U &s, std::string &out) {
    out.clear();
    for (C c : s) {
        if (c >= 128) return false;
        out += (char)((c >= 'A' && c <= 'Z') ? c + 32 : c);
    }
    return true;
}
static inline bool in_words(const std::set<std::string> &w, const U &s) {
    std::string a;
    return ascii_lower(s, a) && w.count(a) > 0;
}

static const U CLOSERS = U"\"'”’»)]";
static const U OPENERS = U"\"'“‘«([";
static const U TRAILING_PUNCT = U".,;:!?\"'”’»)]";
static const U DIALOGUE_OPENERS = U"\"'“”„‟«»‘’‚‛‹›「『—―";
static const std::set<std::string> ABBREVIATIONS = {
    "mr", "mrs", "ms", "mx", "dr", "prof", "sr", "sra", "srta", "jr", "st", "ste", "mt", "rev", "hon", "gen", "col",
    "capt", "lt", "sgt", "gov", "sen", "rep", "pres", "vs", "approx", "dept", "est", "fig", "figs", "vol", "vols",
    "cf", "al", "ca", "fr", "jan", "feb", "aug", "sep", "sept", "oct", "nov", "dec",
    "nr", "bzw", "vgl", "ggf", "evtl", "inkl", "zzgl", "sog", "hr", "frl", "str",
    "mme", "mlle", "mm", "av", "bd", "dra", "ud", "uds", "sig", "dott", "ing", "avv", "dhr", "mevr", "bijv", "blz"};
static const std::set<std::string> NO_SPACE_LEFT_EXCLUDE = {
    "inc", "ltd", "llc", "corp", "etc", "bros", "ave", "blvd", "univ", "assn", "intl", "natl", "govt", "sec", "abs",
    "art", "ibid", "viz", "pts", "nos"};
static const std::set<std::string> NO_SPACE_RIGHT_EXCLUDE = {
    "com", "org", "net", "edu", "gov", "mil", "int", "info", "biz", "io", "ai", "app", "dev", "co", "uk", "de", "fr",
    "es", "it", "nl", "eu", "us", "ch", "at", "be", "tv", "me", "ly", "js", "ts", "py", "txt", "pdf", "html", "htm",
    "php", "exe", "jpg", "png", "gif", "csv", "json", "xml", "doc", "docx", "md"};

static const int SHORT_FINAL_SENTENCE_WORDS = 2, SHORT_FINAL_SENTENCE_MAX_CHARS = 40;

// _DOTTED_ABBREVIATION_RE.fullmatch: (?:[^\W\d_]{1,3}\.)+[^\W\d_]{1,3}: parts of 1-3 letters between dots, at least one dot
static bool dotted_abbreviation(const U &w) {
    int parts = 0;
    size_t i = 0;
    while (true) {
        size_t j = i;
        while (j < w.size() && is_rw(w[j])) j++;
        const size_t len = j - i;
        if (len < 1 || len > 3) return false;
        parts++;
        if (j == w.size()) return parts >= 2;
        if (w[j] != '.') return false;
        i = j + 1;
    }
}
// _abbreviation_word(word, after)
static bool abbreviation_word(const U &word, const U &after) {
    if (in_words(ABBREVIATIONS, word)) return true;
    if (word.size() == 1 && is_alpha(word[0])) return true;
    if (dotted_abbreviation(word)) return true;
    if (str_isdigit(word) && word.size() <= 2) return true;
    std::string a;
    if (ascii_lower(word, a) && (a == "no" || a == "nr") && !after.empty() && is_digit(after[0])) return true;
    return false;
}

struct Cut { int64_t stop, cut; };

// _no_space_sentence_end(text, stop): the "." at stop (between two letters) ends a sentence
static bool no_space_sentence_end(const U &text, int64_t stop) {
    const int64_t start = last_ws(text, stop) + 1;
    int64_t end = (int64_t)text.size();
    for (C c : {C(' '), C('\t'), C('\n')}) { const int64_t f = find(text, c, stop); if (f >= 0) end = std::min(end, f); }
    const U left = lstrip_set(sub(text, start, stop), OPENERS);
    const U right = rstrip_set(sub(text, stop + 1, end), TRAILING_PUNCT);
    U letters;
    for (C c : left) if (c != '\'' && c != 0x2019) letters += c;
    if (!str_isalpha(letters) || letters.size() < 3) return false;
    if (!is_lower(left.back())) return false;
    if (!(letters.size() >= 4 || !is_upper(left[0]))) return false;
    if (in_words(ABBREVIATIONS, left) || in_words(NO_SPACE_LEFT_EXCLUDE, left)) return false;
    return right.size() >= 2 && str_isalpha(right) && is_upper(right[0]) && str_islower(tail(right, 1)) &&
           !in_words(NO_SPACE_RIGHT_EXCLUDE, right);
}

// _sentence_cuts(text, no_space): (index of the terminator, cut offset after it) for each sentence end
static std::vector<Cut> sentence_cuts(const U &text, bool no_space = true) {
    std::vector<Cut> cuts;
    const size_t n = text.size();
    auto punct = [](C c) { return c == '.' || c == '!' || c == '?'; };
    size_t p = 0;
    while (p < n) {  // _SENTENCE_END_RE = [.!?]+ closers* (?=\s|$), finditer
        if (!punct(text[p])) { p++; continue; }
        size_t e1 = p;
        while (e1 < n && punct(text[e1])) e1++;
        size_t e2 = e1;
        while (e2 < n && in_set(CLOSERS, text[e2])) e2++;
        if (!(e2 == n || is_space(text[e2]))) { p = e1; continue; }  // no start inside the run matches either
        const size_t run_len = e1 - p;
        const bool closers = e2 > e1;
        const U after = lstrip(sub(text, (int64_t)e2, (int64_t)e2 + 32));
        const bool lower_next = !after.empty() && is_lower(after[0]);
        const C last = text[e1 - 1];
        const size_t mstart = p;
        p = e2;
        if (lower_next && (closers || last == '!' || last == '?')) continue;
        if (run_len == 1 && last == '.') {
            const int64_t stop = (int64_t)mstart;
            const U word = lstrip_set(sub(text, last_ws(text, stop) + 1, stop), OPENERS);
            if (abbreviation_word(word, after) || (lower_next && (word.size() <= 4 || (!word.empty() && is_upper(word[0]))))) continue;
        } else {
            bool dots = true;
            for (size_t i = mstart; i < e1; i++) dots &= text[i] == '.';
            if (dots) continue;
        }
        cuts.push_back({(int64_t)mstart, (int64_t)e2});
    }
    if (!no_space) return cuts;
    std::vector<Cut> joins;
    for (size_t i = 1; i + 1 < n; i++)  // _NO_SPACE_END_RE = (?<=[^\W\d_])\.(?=[^\W\d_])
        if (text[i] == '.' && is_rw(text[i - 1]) && is_rw(text[i + 1]) && no_space_sentence_end(text, (int64_t)i))
            joins.push_back({(int64_t)i, (int64_t)i + 1});
    if (joins.empty()) return cuts;
    cuts.insert(cuts.end(), joins.begin(), joins.end());
    std::sort(cuts.begin(), cuts.end(), [](const Cut &a, const Cut &b) { return a.stop != b.stop ? a.stop < b.stop : a.cut < b.cut; });
    return cuts;
}

// ends_on_short_sentence(chunk)
static bool ends_on_short_sentence(const U &chunk_in) {
    const U chunk = strip(chunk_in);
    int64_t inner = -1;
    for (const Cut &c : sentence_cuts(chunk)) if (c.cut < (int64_t)chunk.size()) inner = c.cut;
    const U fin = inner >= 0 ? strip(tail(chunk, inner)) : chunk;
    const int64_t words = count_words(fin);
    return words > 0 && words <= SHORT_FINAL_SENTENCE_WORDS && (int64_t)fin.size() <= SHORT_FINAL_SENTENCE_MAX_CHARS;
}

// _one_word_before_dialogue(moved, following, spaced)
static bool one_word_before_dialogue(const U &moved, const U &following, bool spaced = true) {
    const U head = lstrip(following);
    return count_words(moved) == 1 && head.size() >= 2 && in_set(DIALOGUE_OPENERS, head[0]) && !is_space(head[1]) &&
           ((!following.empty() && is_space(following[0])) || !spaced);
}

// _cut_before_short_final_sentence(text, split_at, window_start)
static int64_t cut_before_short_final_sentence(const U &text, int64_t split_at, int64_t window_start) {
    const U head = sub(text, 0, split_at);
    if (!ends_on_short_sentence(head)) return split_at;
    const int64_t end = (int64_t)rstrip(head).size();
    const std::vector<Cut> cuts = sentence_cuts(head, false);
    for (size_t i = cuts.size(); i-- > 0;) {
        if (cuts[i].stop < window_start) break;
        if (cuts[i].cut < end && !ends_on_short_sentence(sub(head, 0, cuts[i].cut))) {
            if (one_word_before_dialogue(tail(head, cuts[i].cut), tail(text, split_at))) return split_at;
            return cuts[i].cut;
        }
    }
    return split_at;
}

// _known_non_end(text, stop)
static bool known_non_end(const U &text, int64_t stop) {
    if (text[(size_t)stop] != '.') return false;
    const int64_t n = (int64_t)text.size();
    int64_t end = stop + 1;
    while (end < n && in_set(CLOSERS, text[(size_t)end])) end++;
    if ((stop > 0 && text[(size_t)stop - 1] == '.') || (end < n && text[(size_t)end] == '.')) return false;
    U word = lstrip_set(sub(text, last_ws(text, stop) + 1, stop), OPENERS);
    if (end == stop + 1 && end < n && !is_space(text[(size_t)end])) {
        if (!dotted_abbreviation(word)) word = tail(word, rfind(word, '.', 0, (int64_t)word.size()) + 1);
        return !is_upper(text[(size_t)end]) || abbreviation_word(word, tail(text, end));
    }
    return abbreviation_word(word, lstrip(sub(text, end, end + 32)));
}

static bool inside_number(const U &text, int64_t index) {
    return index > 0 && index < (int64_t)text.size() - 1 && is_digit(text[(size_t)index - 1]) && is_digit(text[(size_t)index + 1]);
}

// _last_sentence_cut(text, start, limit): the sentence-first cut, or -1
static int64_t last_sentence_cut(const U &text, int64_t start, int64_t limit) {
    int64_t best = -1;
    for (const Cut &c : sentence_cuts(text, false)) {
        if (c.stop >= limit) break;
        if (c.stop >= start && c.cut <= limit) best = c.cut;
    }
    if (best >= 0) return best;
    for (int64_t stop = limit - 1; stop >= start; stop--) {
        const C ch = text[(size_t)stop];
        if ((ch == '.' || ch == '!' || ch == '?') && !known_non_end(text, stop)) {
            int64_t cut = stop + 1;
            while (cut < limit && in_set(CLOSERS, text[(size_t)cut])) cut++;
            return cut;
        }
    }
    return -1;
}

static int64_t weighted_length(const U &s, int64_t digit_weight) {
    int64_t n = (int64_t)s.size();
    for (C c : s) if (is_digit(c)) n += digit_weight - 1;
    return n;
}

static std::vector<U> split_segment(const U &segment, int64_t max_chars, int64_t digit_weight, bool avoid) {
    auto prefix_limit = [&](const U &seg) -> int64_t {
        int64_t cost = 0;
        for (size_t i = 0; i < seg.size(); i++) {
            const int64_t next = cost + (is_digit(seg[i]) ? digit_weight : 1);
            if (next > max_chars) return std::max<int64_t>(1, (int64_t)i);
            cost = next;
        }
        return (int64_t)seg.size();
    };
    U remainder = strip(segment);
    std::vector<U> pieces;
    while (weighted_length(remainder, digit_weight) > max_chars) {
        const int64_t limit = prefix_limit(remainder);
        const int64_t win = (int64_t)((double)limit * 0.3);
        int64_t split_at = last_sentence_cut(remainder, win, limit);
        if (split_at < 0) {
            int64_t boundary = -1;
            const U tiers[2] = {U";:", U","};
            for (const U &chars : tiers) {
                auto last_of = [&](int64_t end) {
                    int64_t m = -1;
                    for (C c : chars) m = std::max(m, rfind(remainder, c, 0, end));
                    return m;
                };
                boundary = last_of(limit);
                while (boundary > 0 && inside_number(remainder, boundary)) boundary = last_of(boundary);
                if (boundary >= 0) break;
            }
            if (boundary >= 0) split_at = boundary + 1;
            else {
                const int64_t ws = std::max({rfind(remainder, ' ', 0, limit + 1), rfind(remainder, '\t', 0, limit + 1),
                                             rfind(remainder, '\n', 0, limit + 1)});
                split_at = ws > 0 ? ws : limit;
            }
        }
        if (avoid) split_at = cut_before_short_final_sentence(remainder, split_at, win);
        pieces.push_back(strip(sub(remainder, 0, split_at)));
        remainder = strip(tail(remainder, split_at));
    }
    if (!remainder.empty()) pieces.push_back(remainder);
    std::vector<U> merged;
    for (const U &piece : pieces) {
        if (!merged.empty() && !has_alnum(piece)) merged.back() += piece;
        else if (!merged.empty() && !has_alnum(merged.back())) merged.back() += piece;
        else merged.push_back(piece);
    }
    if (avoid) {
        bool over = false;
        for (const U &p : merged) over |= weighted_length(p, digit_weight) > max_chars;
        if (over) {
            const std::vector<U> plain = split_segment(segment, max_chars, digit_weight, false);
            bool ok = true;
            for (const U &p : plain) ok &= weighted_length(p, digit_weight) <= max_chars;
            if (ok) return plain;
        }
    }
    return merged;
}

// split_long_text(str) (NO_SHORT_FINAL_SENTENCE and SPLIT_SENTENCE_CUTS on)
static std::vector<U> split_long_text(const U &text, int64_t max_chars = 350, int64_t digit_weight = 1) {
    return split_segment(text, max_chars, digit_weight, true);
}

// merge_short_pieces(pieces) with one key (all neighbours may join)
static std::vector<U> merge_short_pieces(std::vector<U> pieces, int64_t min_chars = 50, int64_t max_chars = 400,
                                         int64_t digit_weight = 1) {
    bool changed = true;
    while (changed && pieces.size() > 1) {
        changed = false;
        for (size_t index = 0; index < pieces.size(); index++) {
            if ((int64_t)pieces[index].size() >= min_chars) continue;
            int64_t order[2] = {(int64_t)index - 1, (int64_t)index};
            if (ends_on_short_sentence(pieces[index]) &&
                !(index + 1 < pieces.size() && one_word_before_dialogue(pieces[index], pieces[index + 1], false))) {
                order[0] = (int64_t)index;
                order[1] = (int64_t)index - 1;
            }
            for (int64_t left : order) {
                if (left < 0 || left + 1 >= (int64_t)pieces.size()) continue;
                const U joined = pieces[(size_t)left] + U(U" ") + pieces[(size_t)left + 1];
                if (weighted_length(joined, digit_weight) <= max_chars) {
                    pieces[(size_t)left] = joined;
                    pieces.erase(pieces.begin() + left + 1);
                    changed = true;
                    break;
                }
            }
            if (changed) break;
        }
    }
    return pieces;
}

// _first_piece_cut(text, min_chars, max_chars, digit_weight, beyond): the cut offset that ends a short first piece, or -1
static int64_t first_piece_cut(const U &text, int64_t min_chars, int64_t max_chars, int64_t digit_weight, int64_t beyond) {
    auto size = [&](int64_t cut) -> int64_t {  // weighted head size, or -1 (None)
        const U head = strip(sub(text, 0, cut));
        const bool ok = weighted_length(head, digit_weight) >= min_chars &&
                        weighted_length(strip(tail(text, cut)), digit_weight) >= min_chars && !ends_on_short_sentence(head);
        return ok ? weighted_length(head, digit_weight) : -1;
    };
    std::vector<int64_t> sentence, clause;
    const int64_t rlen = (int64_t)rstrip(text).size();
    for (const Cut &c : sentence_cuts(text, false)) if (c.cut < rlen) sentence.push_back(c.cut);
    for (int64_t i = 0; i < (int64_t)text.size(); i++) {
        const C ch = text[(size_t)i];
        if ((ch == ';' || ch == ':' || ch == ',') && i + 1 < (int64_t)text.size() && is_space(text[(size_t)i + 1]) && !inside_number(text, i))
            clause.push_back(i + 1);
    }
    std::vector<std::pair<int64_t, int64_t>> tiers[2];
    for (int64_t cut : sentence) tiers[0].push_back({cut, size(cut)});
    for (int64_t cut : clause) tiers[1].push_back({cut, size(cut)});
    for (auto &tier : tiers) {
        int64_t within = -1;
        for (auto &cn : tier) if (cn.second >= 0 && cn.second <= max_chars) within = cn.first;
        if (within >= 0) return within;
    }
    for (auto &tier : tiers)
        for (auto &cn : tier) if (cn.second >= 0 && max_chars < cn.second && cn.second <= beyond) return cn.first;
    return -1;
}

// ends_sentence(piece)
static bool ends_sentence(const U &piece) {
    const U text = rstrip(piece);
    if (text.empty()) return false;
    for (const Cut &c : sentence_cuts(text, false)) if (c.cut >= (int64_t)text.size()) return true;
    return false;
}

// first_segment_pieces(pieces, first_chars, growth, min_chars, digit_weight)
static std::vector<U> first_segment_pieces(const std::vector<U> &pieces, int64_t first_chars, double growth = 0.0,
                                           int64_t min_chars = 50, int64_t digit_weight = 1) {
    if (pieces.empty() || weighted_length(strip(pieces[0]), digit_weight) <= first_chars) return pieces;
    U rest = strip(pieces[0]);
    std::vector<U> head;
    int64_t bound = first_chars;
    while (weighted_length(rest, digit_weight) > bound) {
        const int64_t cut = first_piece_cut(rest, min_chars, bound, digit_weight, head.empty() ? 2 * first_chars : 0);
        if (cut < 0) break;
        head.push_back(strip(sub(rest, 0, cut)));
        rest = strip(tail(rest, cut));
        if (growth <= 0) break;
        int64_t sum = 0;
        for (const U &p : head) sum += weighted_length(p, digit_weight);
        bound = (int64_t)(growth * (double)sum);
    }
    std::vector<U> out = head;
    out.push_back(rest);
    out.insert(out.end(), pieces.begin() + 1, pieces.end());
    return out;
}

// What the streaming route does with one sanitized text (tontaube/main.py _prepare_streaming_request, then
// tontaube/direct/stream.py generate): the splitter's pieces, merged, and with a short first segment the first piece cut.
struct SplitCfg {
    int64_t max_chars = 350;       // MAX_TEXT_CHARS_PER_CHUNK
    int64_t merged_max = 400;      // MAX_MERGED_PIECE_CHARS
    int64_t min_piece = 50;        // SHORT_PIECE_CHARS
    bool short_first = false;      // first_segment "short" (start modes fast / fastest only)
    int64_t first_chars = 110;     // STREAM_MODEL_FIRST_SEGMENT_CHARS
    double first_growth = 2.0;     // STREAM_MODEL_FIRST_SEGMENT_GROWTH
    int64_t first_lookahead = 50;  // STREAM_MODEL_FIRST_LOOKAHEAD_CHARS (a first window that does not end a sentence)
    int64_t lookahead = 50;        // the other windows' lookahead (_text_window default)
};
struct Plan {
    std::vector<U> pieces;
    int64_t look0 = 50;  // the first window's lookahead characters
};
static Plan plan_text(const U &sanitized, const SplitCfg &c = SplitCfg()) {
    Plan p;
    p.look0 = c.lookahead;
    p.pieces = split_long_text(sanitized, c.max_chars);
    if (p.pieces.size() > 1) p.pieces = merge_short_pieces(p.pieces, c.min_piece, c.merged_max);
    if (c.short_first && !p.pieces.empty()) {
        p.pieces = first_segment_pieces(p.pieces, c.first_chars, c.first_growth, c.min_piece);
        p.look0 = ends_sentence(p.pieces[0]) ? 0 : c.first_lookahead;
    }
    return p;
}

}  // namespace tsplit
