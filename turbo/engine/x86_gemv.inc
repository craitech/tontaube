// x86 linear-layer kernels of tt_engine.cpp, one body for every x86 family. tt_engine.cpp includes this file once per
// instruction set inside its own namespace (x86_avx2, x86_avxvnni, x86_avx512, and x86_emu512 in test builds), after
// defining the X_* macros below; nothing here is x86-specific beyond those macros.
//
// Layout (Lin::pack_x86, rows in blocks of X_VR = the vector's 32-bit lanes: 8 for AVX2 / AVX-VNNI, 16 for AVX-512):
// lane r of every vector is row r of the block, so a block's outputs come out as one vector and no horizontal sums are
// needed. Per block and group the codes come in chunks; one 32-bit word per row and chunk:
//   q4 (group 64 inputs, 8 chunks of 8 inputs): the low 16 bits hold the codes of inputs 2p (p = 0..3) in nibble p,
//      the high 16 bits those of inputs 2p + 1, so (word >> 4p) & 0x000F per 16-bit lane is the int16 pair
//      (code[2p], code[2p + 1]) that VPMADDWD / VPDPWSSD multiplies with the activation pair (x[2p], x[2p + 1]).
//   q8 (group 128 inputs, 32 chunks of 4 inputs): bytes (c0, c2, c1, c3); sign extension of the even / odd bytes per
//      16-bit lane gives the pairs (c0, c1) and (c2, c3).
//   then fp16 scales[X_VR], fp16 mins[X_VR].
// The activations are the int16 codes of quantize() (Act::q); a pair of them is one broadcast 32-bit word.
//
// Arithmetic: the integer dot product of a row and an activation group is exact (any order); the float part is the
// scalar path's, lane by lane, in the same order: acc = fma(d, scale * xscale, acc), mt = fma(min, xsum, mt) per
// activation group, y = (acc + mt) + bias. gemv_scalar compiled with FMA contraction (the desktop build: GNU dialect,
// -march with FMA) does exactly this, so the results are bit-identical to it (kernel_test checks).
//
// Macros: X_VR, X_VI / X_VF (int / float vector types), X_ATTR (the target attribute), X_LOAD(p), X_AND(a, b),
// X_SRLI16 / X_SRAI16 / X_SLLI16(a, n) (shifts per 16-bit lane), X_SET1_EPI16(v), X_ZERO_I(), X_BCAST32(p) (32-bit word
// at p in every lane), X_DPWSSD(acc, a, b) (acc + pairwise int16 products), X_ZERO_F(), X_CVT(i) (int32 -> float),
// X_LOAD_HALF(p) (X_VR fp16 -> float), X_SET1_F(v), X_MUL, X_ADD, X_FMA(a, b, c) (a * b + c, one rounding),
// X_STORE_F(p, v).

static inline int32_t ld32(const int16_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return v;
}

template <int M>
X_ATTR static void gemv_q4_t(const Lin &L, const Act *acts, float *y, int64_t ystride, int64_t b0, int64_t b1) {
    const int64_t G = L.G, rec = 36 * X_VR;
    const X_VI m4 = X_SET1_EPI16(0x000F);
    for (int64_t b = b0; b < b1; b++) {
        const uint8_t *p = L.packed + b * G * rec;
        X_VF acc[M], mt[M];
        for (int m = 0; m < M; m++) { acc[m] = X_ZERO_F(); mt[m] = X_ZERO_F(); }
        for (int64_t g = 0; g < G; g++, p += rec) {
            X_VI d[M];
            for (int m = 0; m < M; m++) d[m] = X_ZERO_I();
            for (int c = 0; c < 8; c++) {
                const X_VI w = X_LOAD(p + c * 4 * X_VR);
                const X_VI v0 = X_AND(w, m4), v1 = X_AND(X_SRLI16(w, 4), m4), v2 = X_AND(X_SRLI16(w, 8), m4);
                const X_VI v3 = X_SRLI16(w, 12);
                for (int m = 0; m < M; m++) {
                    const int16_t *xq = acts[m].q.data() + g * 64 + c * 8;
                    d[m] = X_DPWSSD(d[m], v0, X_BCAST32(xq));
                    d[m] = X_DPWSSD(d[m], v1, X_BCAST32(xq + 2));
                    d[m] = X_DPWSSD(d[m], v2, X_BCAST32(xq + 4));
                    d[m] = X_DPWSSD(d[m], v3, X_BCAST32(xq + 6));
                }
            }
            const X_VF ws = X_LOAD_HALF(p + 32 * X_VR), wm = X_LOAD_HALF(p + 34 * X_VR);
            for (int m = 0; m < M; m++) {
                acc[m] = X_FMA(X_CVT(d[m]), X_MUL(ws, X_SET1_F(acts[m].s[g])), acc[m]);
                mt[m] = X_FMA(wm, X_SET1_F(acts[m].xs[g]), mt[m]);
            }
        }
        for (int m = 0; m < M; m++) {
            float out[X_VR];
            X_STORE_F(out, X_ADD(acc[m], mt[m]));
            for (int r = 0; r < X_VR; r++) {
                const int64_t n = b * X_VR + r;
                if (n < L.N) y[m * ystride + n] = out[r] + (L.bias ? L.bias[n] : 0.f);
            }
        }
    }
}

template <int M>
X_ATTR static void gemv_q8_t(const Lin &L, const Act *acts, float *y, int64_t ystride, int64_t b0, int64_t b1) {
    const int64_t G = L.G, rec = 132 * X_VR;
    for (int64_t b = b0; b < b1; b++) {
        const uint8_t *p = L.packed + b * G * rec;
        X_VF acc[M], mt[M];
        for (int m = 0; m < M; m++) { acc[m] = X_ZERO_F(); mt[m] = X_ZERO_F(); }
        for (int64_t g = 0; g < G; g++, p += rec) {
            const X_VF ws = X_LOAD_HALF(p + 128 * X_VR), wm = X_LOAD_HALF(p + 130 * X_VR);
            for (int h = 0; h < 2; h++) {
                const int64_t ga = g * 2 + h;
                X_VI d[M];
                for (int m = 0; m < M; m++) d[m] = X_ZERO_I();
                for (int c = 0; c < 16; c++) {
                    const X_VI w = X_LOAD(p + (h * 16 + c) * 4 * X_VR);
                    const X_VI va = X_SRAI16(X_SLLI16(w, 8), 8), vb = X_SRAI16(w, 8);
                    for (int m = 0; m < M; m++) {
                        const int16_t *xq = acts[m].q.data() + ga * 64 + c * 4;
                        d[m] = X_DPWSSD(d[m], va, X_BCAST32(xq));
                        d[m] = X_DPWSSD(d[m], vb, X_BCAST32(xq + 2));
                    }
                }
                for (int m = 0; m < M; m++) {
                    acc[m] = X_FMA(X_CVT(d[m]), X_MUL(ws, X_SET1_F(acts[m].s[ga])), acc[m]);
                    mt[m] = X_FMA(wm, X_SET1_F(acts[m].xs[ga]), mt[m]);
                }
            }
        }
        for (int m = 0; m < M; m++) {
            float out[X_VR];
            X_STORE_F(out, X_ADD(acc[m], mt[m]));
            for (int r = 0; r < X_VR; r++) {
                const int64_t n = b * X_VR + r;
                if (n < L.N) y[m * ystride + n] = out[r] + (L.bias ? L.bias[n] : 0.f);
            }
        }
    }
}

// Blocks b0..b1-1 of L for M (1..8) activation rows: y[m * ystride + n].
X_ATTR static void gemv(const Lin &L, const Act *acts, int M, float *y, int64_t ystride, int64_t b0, int64_t b1) {
#define TT_X_CASE(MM) case MM: { if (L.kind == 0) gemv_q4_t<MM>(L, acts, y, ystride, b0, b1); \
                                 else gemv_q8_t<MM>(L, acts, y, ystride, b0, b1); } break;
    switch (M) {
        TT_X_CASE(1) TT_X_CASE(2) TT_X_CASE(3) TT_X_CASE(4) TT_X_CASE(5) TT_X_CASE(6) TT_X_CASE(7) TT_X_CASE(8)
        default: break;
    }
#undef TT_X_CASE
}
