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

// NonCartesian / MRF: `(B, C, H, W, D)` against the NUFFT batch `(B, D, C, H, W)` complex.
__device__ __forceinline__ unsigned long long nc_index(unsigned long long i, unsigned c, unsigned h,
                                                       unsigned w, unsigned d) {
    unsigned long long per = (unsigned long long)c * h * w * d, b = i / per, r = i % per;
    unsigned dd = r % d; r /= d;
    unsigned ww = r % w; r /= w;
    unsigned hh = r % h;
    unsigned cc = r / h;
    return b * per + (((unsigned long long)dd * c + cc) * h + hh) * w + ww;
}

// The host's `.float()` magnitude: |z| correctly rounded for complex, float64 narrowed.
#define NC_LIFT(NAME, T, MAG)                                                                     \
extern "C" __global__ void NAME(const T* x, float2* z, unsigned c, unsigned h, unsigned w,        \
                                unsigned d, unsigned long long n) {                               \
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;             \
    if (i >= n) return;                                                                           \
    T v = x[i];                                                                                   \
    z[nc_index(i, c, h, w, d)] = make_float2(MAG, 0.0f);                                          \
}
NC_LIFT(nc_lift_f4, float, v)
NC_LIFT(nc_lift_f8, double, (float)v)
NC_LIFT(nc_lift_c8, float2, hypot_cr(v.x, v.y))
NC_LIFT(nc_lift_c16, double2, (float)hypot64_cr(v.x, v.y))

// `|z| * s` back to `(B, C, H, W, D)` (`s` = 1 is exact).
extern "C" __global__ void nc_mag(const float2* z, float* y, float s, unsigned c, unsigned h,
                                  unsigned w, unsigned d, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 v = z[nc_index(i, c, h, w, d)];
    y[i] = hypot_cr(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
}

// The host's noise: `k += (re * s, im * s)` with `re`, `im` the item's two normal fields.
extern "C" __global__ void nc_noise(float2* k, const float* nz, float s, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 v = k[i];
    k[i] = make_float2(__fadd_rn(v.x, __fmul_rn(nz[i], s)), __fadd_rn(v.y, __fmul_rn(nz[n + i], s)));
}

// `b` copies of the `n`-float table `t`.
extern "C" __global__ void nc_bcast(const float* t, float* y, unsigned long long n,
                                    unsigned long long total) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i < total) y[i] = t[i % n];
}

// MRF spiral Toeplitz: images `(items, H, W)` placed top-left on zero grids `(items, 2H, 2W)`.
extern "C" __global__ void mr_pad(const float2* z, float2* g, unsigned h, unsigned w,
                                  unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned q = i % (2 * w), p = (i / (2 * w)) % (2 * h);
    unsigned long long it = i / (4ull * h * w);
    g[i] = (p < h && q < w) ? z[(it * h + p) * w + q] : make_float2(0.0f, 0.0f);
}

// `g *= khat` per grid, in the host's complex product order.
extern "C" __global__ void mr_mul(float2* g, const float2* kh, unsigned long long cells,
                                  unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 a = g[i], b = kh[i % cells];
    g[i] = make_float2(__fsub_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)),
                       __fadd_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x)));
}

// `|g * s|` of the top-left `(H, W)` of each grid, back to `(B, C, H, W, D)`.
extern "C" __global__ void mr_mag(const float2* g, float* y, float s, unsigned c, unsigned h,
                                  unsigned w, unsigned d, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long j = nc_index(i, c, h, w, d);
    unsigned long long it = j / ((unsigned long long)h * w), r = j % ((unsigned long long)h * w);
    float2 v = g[(it * 2 * h + r / w) * 2 * w + r % w];
    y[i] = hypot_cr(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
}

// SliceProfile: the host's `correlate1d` (float64, its tap order, zero extension, one rounding)
// at plane `(j / rep) * r` of each item; `w` holds `K` taps per item, `f` `(sym, r, rep)`.
__device__ __forceinline__ double sp_at(const float* x, long long c, unsigned n,
                                        unsigned long long base, unsigned long long st) {
    return (c < 0 || c >= (long long)n) ? 0.0 : (double)x[base + (unsigned long long)c * st];
}
__device__ __forceinline__ double sp_at(const double* x, long long c, unsigned n,
                                        unsigned long long base, unsigned long long st) {
    return (c < 0 || c >= (long long)n) ? 0.0 : (double)(float)x[base + (unsigned long long)c * st];
}
template <typename T>
__device__ void sp_body(const T* x, T* y, const double* w, const int* f, unsigned K, unsigned s1,
                        unsigned n, unsigned long long st, unsigned long long per,
                        unsigned long long total) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned long long k = i / per;
    unsigned j = (unsigned)((i / st) % n);
    unsigned long long base = i - (unsigned long long)j * st;
    const double* wk = w + k * K;
    int sym = f[3 * k], r = f[3 * k + 1], rep = f[3 * k + 2];
    long long c = (long long)((j / rep) * r);
    unsigned s2 = K - s1 - 1;
    double acc;
    if (sym != 0) {
        acc = __dmul_rn(sp_at(x, c, n, base, st), wk[s1]);
        for (unsigned d = s1; d >= 1; --d) {
            double lo = sp_at(x, c - d, n, base, st), hi = sp_at(x, c + d, n, base, st);
            double v = sym > 0 ? __dadd_rn(lo, hi) : __dsub_rn(lo, hi);
            acc = __dadd_rn(acc, __dmul_rn(v, wk[s1 - d]));
        }
    } else {
        acc = __dmul_rn(sp_at(x, c + s2, n, base, st), wk[s1 + s2]);
        for (unsigned t = 0; t < s1 + s2; ++t)
            acc = __dadd_rn(acc, __dmul_rn(sp_at(x, c - (long long)s1 + t, n, base, st), wk[t]));
    }
    y[i] = (T)__double2float_rn(acc);
}
extern "C" __global__ void sp_corr_f4(const float* x, float* y, const double* w, const int* f,
                                      unsigned K, unsigned s1, unsigned n, unsigned long long st,
                                      unsigned long long per, unsigned long long total) {
    sp_body(x, y, w, f, K, s1, n, st, per, total);
}
extern "C" __global__ void sp_corr_f8(const double* x, double* y, const double* w, const int* f,
                                      unsigned K, unsigned s1, unsigned n, unsigned long long st,
                                      unsigned long long per, unsigned long long total) {
    sp_body(x, y, w, f, K, s1, n, st, per, total);
}
