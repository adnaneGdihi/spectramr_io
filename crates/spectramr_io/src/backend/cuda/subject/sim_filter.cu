// The slice-profile correlation and the resolution low-pass of the simulation stages.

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
    y[i] = rt_canon((T)__double2float_rn(acc));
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

// ResolutionDegradation: `(B, C, H, W, D)` to complex planes `(B C D, H, W)` with `ifftshift`
// folded into the gather, the centred window kept at `s` (both ortho scales) in the unshifted
// spectrum, and `fftshift` folded into the way back; `win` is `(kh, kw, pass)` per item.
__device__ __forceinline__ unsigned long long rs_src(unsigned long long j, unsigned c, unsigned h,
                                                     unsigned w, unsigned d, unsigned sh,
                                                     unsigned sw) {
    unsigned q = j % w, r = (j / w) % h;
    unsigned long long p = j / ((unsigned long long)h * w);
    unsigned dd = p % d, cc = (p / d) % c;
    unsigned long long b = p / ((unsigned long long)d * c);
    unsigned rr = (r + sh) % h, qq = (q + sw) % w;
    return (((b * c + cc) * h + rr) * w + qq) * d + dd;
}
#define RS_LIFT(NAME, T, Z, MK)                                                                   \
extern "C" __global__ void NAME(const T* x, Z* z, unsigned c, unsigned h, unsigned w, unsigned d,   \
                                unsigned long long n) {                                           \
    unsigned long long j = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;             \
    if (j >= n) return;                                                                           \
    T v = x[rs_src(j, c, h, w, d, h / 2, w / 2)];                                                 \
    z[j] = MK;                                                                                    \
}
RS_LIFT(rs_lift_f4, float, float2, make_float2(v, 0.0f))
RS_LIFT(rs_lift_f8, double, double2, make_double2(v, 0.0))
RS_LIFT(rs_lift_c8, float2, float2, v)
RS_LIFT(rs_lift_c16, double2, double2, v)

__device__ __forceinline__ bool rs_keep(unsigned u, unsigned n, unsigned k) {
    unsigned i = (u + n / 2) % n, a = k < n ? k : n, lo = n / 2 - a / 2;
    return i >= lo && i < lo + a;
}
#define RS_MASK(NAME, Z, S, MUL)                                                                  \
extern "C" __global__ void NAME(Z* z, const int* win, unsigned h, unsigned w, S s,                \
                                unsigned long long planes, unsigned long long n) {                \
    unsigned long long j = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;             \
    if (j >= n) return;                                                                           \
    unsigned long long k = j / ((unsigned long long)h * w) / planes;                              \
    unsigned q = j % w, r = (j / w) % h;                                                          \
    Z v = z[j];                                                                                   \
    bool keep = rs_keep(r, h, win[3 * k]) && rs_keep(q, w, win[3 * k + 1]);                       \
    v.x = keep ? MUL(v.x, s) : (S)0;                                                              \
    v.y = keep ? MUL(v.y, s) : (S)0;                                                              \
    z[j] = v;                                                                                     \
}
RS_MASK(rs_mask_c8, float2, float, __fmul_rn)
RS_MASK(rs_mask_c16, double2, double, __dmul_rn)

#define RS_OUT(NAME, T, Z, GET)                                                                   \
extern "C" __global__ void NAME(const T* x, const Z* z, T* y, const int* win, unsigned c,          \
                                unsigned h, unsigned w, unsigned d, unsigned long long n) {        \
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;             \
    if (i >= n) return;                                                                           \
    unsigned long long per = (unsigned long long)c * h * w * d, k = i / per;                       \
    if (win[3 * k + 2]) { y[i] = x[i]; return; }                                                   \
    unsigned dd = i % d, q = (i / d) % w, r = (i / ((unsigned long long)d * w)) % h;               \
    unsigned cc = (i / ((unsigned long long)d * w * h)) % c;                                       \
    unsigned rr = (r + (h + 1) / 2) % h, qq = (q + (w + 1) / 2) % w;                               \
    Z v = z[(((k * c + cc) * d + dd) * h + rr) * w + qq];                                          \
    y[i] = rt_canon(GET);                                                                         \
}
RS_OUT(rs_out_f4, float, float2, v.x)
RS_OUT(rs_out_f8, double, double2, v.x)
RS_OUT(rs_out_c8, float2, float2, v)
RS_OUT(rs_out_c16, double2, double2, v)

