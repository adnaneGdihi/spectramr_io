// Sim2Rank / DigitalTwin layout: one item of `(B, C, W, H, D)` against its canonical `(D, C, PE, RO)`
// (`PE` is `W` when `pe_w`, else `H`); `back` reads the canonical layout and writes the image one.
#define S2_CANON(NAME, T)                                                                         \
extern "C" __global__ void NAME(const T* src, T* dst, unsigned c, unsigned w, unsigned h,          \
                                unsigned d, unsigned pe_w, unsigned back, unsigned long long n) { \
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;             \
    if (i >= n) return;                                                                           \
    unsigned long long per = (unsigned long long)c * w * h * d;                                   \
    unsigned long long b = i / per, r = i % per;                                                  \
    unsigned dd = r % d; r /= d;                                                                  \
    unsigned hh = r % h; r /= h;                                                                  \
    unsigned ww = r % w;                                                                          \
    unsigned cc = r / w;                                                                          \
    unsigned p = pe_w ? ww : hh, q = pe_w ? hh : ww, np = pe_w ? w : h, nr = pe_w ? h : w;        \
    unsigned long long j = b * per + (((unsigned long long)dd * c + cc) * np + p) * nr + q;       \
    if (back) dst[i] = src[j]; else dst[j] = src[i];                                              \
}
S2_CANON(s2_canon4, unsigned)
S2_CANON(s2_canon8, unsigned long long)

// Item status 1 where a float32 input value is negative (the host's `a < 0.0`: NaN and -0 pass).
extern "C" __global__ void s2_negative(const float* x, int* status, unsigned long long per,
                                       unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i < n && x[i] < 0.0f) status[i / per] = 1;
}

// Item `k`'s status from a degradation call's `d` codes: the first non-zero, plus `base`, unless
// an earlier check already failed the item (the host raises on that one first).
extern "C" __global__ void s2_fold(const int* sd, unsigned d, int* status, unsigned k, unsigned base) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || status[k] != 0) return;
    for (unsigned j = 0; j < d; ++j) {
        if (sd[j] != 0) { status[k] = (int)base + sd[j]; return; }
    }
}

// DigitalTwin: float32 Re/Im coils `(B, 2C, W, H, D)` against complex canonical `(D, C, NP, NR)`
// per item. The centring shifts of `fft2c`/`ifft2c` are folded into the gathers: `tw_join` writes
// `ifftshift(k)`, `tw_cut` reads `fftshift` of the inverse transform (times `s`) into the twin's
// native window, `tw_place` writes `ifftshift` of the window placed in zeros, `tw_split` reads
// `fftshift` of the forward transform (times `s`) back to Re/Im coils.

__device__ __forceinline__ unsigned long long tw_canon(unsigned long long i, unsigned c, unsigned w,
                                                       unsigned h, unsigned d, unsigned pe_w,
                                                       unsigned long long* src_re,
                                                       unsigned long long* plane) {
    unsigned long long pl = (unsigned long long)w * h * d, per = (unsigned long long)c * pl;
    unsigned long long b = i / per, r = i % per;
    unsigned dd = r % d; r /= d;
    unsigned hh = r % h; r /= h;
    unsigned ww = r % w;
    unsigned cc = r / w;
    unsigned np = pe_w ? w : h, nr = pe_w ? h : w;
    unsigned p = pe_w ? ww : hh, q = pe_w ? hh : ww;
    p = (p + (np + 1) / 2) % np;
    q = (q + (nr + 1) / 2) % nr;
    *src_re = (b * 2 * c + 2 * cc) * pl + ((unsigned long long)ww * h + hh) * d + dd;
    *plane = pl;
    return b * per + (((unsigned long long)dd * c + cc) * np + p) * nr + q;
}

extern "C" __global__ void tw_join(const float* x, float2* k, unsigned c, unsigned w, unsigned h,
                                   unsigned d, unsigned pe_w, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long re, pl;
    unsigned long long j = tw_canon(i, c, w, h, d, pe_w, &re, &pl);
    k[j] = make_float2(x[re], x[re + pl]);
}

extern "C" __global__ void tw_split(const float2* k, float* y, unsigned c, unsigned w, unsigned h,
                                    unsigned d, unsigned pe_w, float s, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long re, pl;
    unsigned long long j = tw_canon(i, c, w, h, d, pe_w, &re, &pl);
    float2 v = k[j];
    y[re] = __fmul_rn(v.x, s);
    y[re + pl] = __fmul_rn(v.y, s);
}

// One item: `rows` planes of the shifted `(np, nr)` grid `g` against the `(n0, n1)` window at
// `(o0, o1)` of the centred grid.
extern "C" __global__ void tw_cut(const float2* g, float2* t, unsigned np, unsigned nr, unsigned o0,
                                  unsigned o1, unsigned n0, unsigned n1, float s,
                                  unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned jj = i % n1, ii = (i / n1) % n0;
    unsigned long long row = i / ((unsigned long long)n0 * n1);
    unsigned p = (o0 + ii + (np + 1) / 2) % np, q = (o1 + jj + (nr + 1) / 2) % nr;
    float2 v = g[(row * np + p) * nr + q];
    t[i] = make_float2(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
}

extern "C" __global__ void tw_place(const float2* t, float2* g, unsigned np, unsigned nr,
                                    unsigned o0, unsigned o1, unsigned n0, unsigned n1,
                                    unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned qi = i % nr, pi = (i / nr) % np;
    unsigned long long row = i / ((unsigned long long)np * nr);
    unsigned p = (pi + np / 2) % np, q = (qi + nr / 2) % nr;
    float2 v = make_float2(0.0f, 0.0f);
    if (p >= o0 && p < o0 + n0 && q >= o1 && q < o1 + n1)
        v = t[(row * n0 + (p - o0)) * n1 + (q - o1)];
    g[i] = v;
}
