// KSpaceNormalizationTransform (subject/kspace_norm.rs). Keys are float32 magnitudes as bits
// (non-negative, NaN above +Inf), one run of m per item at decimation `step`, for select.cu.
__device__ __forceinline__ float kn_mag(float2 z) { return hypot_cr(z.x, z.y); }
__device__ __forceinline__ float kn_mag(double2 z) { return (float)hypot64_cr(z.x, z.y); }
__device__ __forceinline__ float kn_f32(float v) { return v; }
__device__ __forceinline__ float kn_f32(double v) { return (float)v; }

// The kspace-domain keys: the magnitude (a, d1, d2, r), cut to its centred patch. A complex x
// holds one value per magnitude; a real x is the stacked (pre, 2, post) pairs (mode 1, with eps)
// or |x| (mode 2).
template <typename T>
__device__ void kn_pkeys_real(const T* x, unsigned long long n, unsigned mode,
                              unsigned long long post, const unsigned long long* d, T e,
                              unsigned long long step, unsigned long long m,
                              unsigned long long b, unsigned* keys) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= b * m) return;
    // d: a, d1, d2, r, s1, s2, c1, c2
    unsigned long long bi = g / m, o = (g % m) * step;
    unsigned long long rr = o % d[3], q = o / d[3], jj = q % d[7], ii = (q / d[7]) % d[6],
                       aa = q / d[7] / d[6];
    unsigned long long idx = ((aa * d[1] + d[4] + ii) * d[2] + d[5] + jj) * d[3] + rr;
    const T* xb = x + bi * n;
    float v;
    if (mode == 1) {
        unsigned long long p = idx / post, j = idx % post;
        T re = xb[2 * p * post + j], im = xb[(2 * p + 1) * post + j];
        v = kn_f32(sqrt(re * re + im * im + e));
    } else {
        v = kn_f32(fabs(xb[idx]));
    }
    keys[g] = __float_as_uint(v);
}
template <typename Z>
__device__ void kn_pkeys_cplx(const Z* x, unsigned long long n, const unsigned long long* d,
                              unsigned long long step, unsigned long long m,
                              unsigned long long b, unsigned* keys) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= b * m) return;
    unsigned long long bi = g / m, o = (g % m) * step;
    unsigned long long rr = o % d[3], q = o / d[3], jj = q % d[7], ii = (q / d[7]) % d[6],
                       aa = q / d[7] / d[6];
    unsigned long long idx = ((aa * d[1] + d[4] + ii) * d[2] + d[5] + jj) * d[3] + rr;
    keys[g] = __float_as_uint(kn_mag(x[bi * n + idx]));
}
extern "C" __global__ void kn_pkeys_f4(const float* x, unsigned long long n, unsigned mode,
                                       unsigned long long post, const unsigned long long* d,
                                       float e, unsigned long long step, unsigned long long m,
                                       unsigned long long b, unsigned* keys) {
    kn_pkeys_real<float>(x, n, mode, post, d, e, step, m, b, keys);
}
extern "C" __global__ void kn_pkeys_f8(const double* x, unsigned long long n, unsigned mode,
                                       unsigned long long post, const unsigned long long* d,
                                       double e, unsigned long long step, unsigned long long m,
                                       unsigned long long b, unsigned* keys) {
    kn_pkeys_real<double>(x, n, mode, post, d, e, step, m, b, keys);
}
extern "C" __global__ void kn_pkeys_c8(const float2* x, unsigned long long n,
                                       const unsigned long long* d, unsigned long long step,
                                       unsigned long long m, unsigned long long b,
                                       unsigned* keys) {
    kn_pkeys_cplx<float2>(x, n, d, step, m, b, keys);
}
extern "C" __global__ void kn_pkeys_c16(const double2* x, unsigned long long n,
                                        const unsigned long long* d, unsigned long long step,
                                        unsigned long long m, unsigned long long b,
                                        unsigned* keys) {
    kn_pkeys_cplx<double2>(x, n, d, step, m, b, keys);
}

// The image domains: x (C, H, W, S) per item (complex64, or real Re/Im channel pairs) as
// complex64 (C, S, H, W) planes in ifftshift order, zero outside rows [k0, k1) x cols [k2, k3).
__device__ __forceinline__ float2 kn_at(const float2* x, unsigned long long at,
                                        unsigned long long) { return x[at]; }
template <typename T>
__device__ __forceinline__ float2 kn_at(const T* x, unsigned long long at,
                                        unsigned long long plane) {
    return make_float2((float)x[at], (float)x[at + plane]);
}
template <typename X>
__device__ void kn_ipack(const X* x, float2* z, const unsigned long long* d, unsigned stride2,
                         unsigned long long b) {
    // d: c, h, w, s, k0, k1, k2, k3
    unsigned long long c = d[0], h = d[1], w = d[2], s = d[3];
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= b * c * s * h * w) return;
    unsigned long long j = g % w, i = (g / w) % h, ss = (g / w / h) % s, cc = (g / w / h / s) % c,
                       bi = g / w / h / s / c;
    unsigned long long si = (i + h / 2) % h, sj = (j + w / 2) % w;
    float2 v = make_float2(0.f, 0.f);
    if (si >= d[4] && si < d[5] && sj >= d[6] && sj < d[7]) {
        unsigned long long plane = h * w * s, ch = stride2 ? 2 * cc : cc;
        unsigned long long per = (stride2 ? 2 * c : c) * plane;
        v = kn_at(x, bi * per + ch * plane + (si * w + sj) * s + ss, plane);
    }
    z[g] = v;
}
#define KNP(TAG, X, S2)                                                                          \
    extern "C" __global__ void kn_ipack_##TAG(const X* x, float2* z, const unsigned long long* d, \
                                              unsigned long long b) {                            \
        kn_ipack<X>(x, z, d, S2, b);                                                             \
    }
KNP(f4, float, 1)
KNP(f8, double, 1)
KNP(c8, float2, 0)

// The RSS over coils (torch's 16-row groups) with eps, or one coil's magnitude, of the inverse
// transform at fftshift and 1/sqrt(H W), at the decimated (S, H, W) positions.
extern "C" __global__ void kn_rss(const float2* z, const unsigned long long* d, float inv,
                                  float e, unsigned long long step, unsigned long long m,
                                  unsigned long long b, unsigned* keys) {
    unsigned long long c = d[0], h = d[1], w = d[2], s = d[3];
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= b * m) return;
    unsigned long long bi = g / m, o = (g % m) * step;
    unsigned long long j = o % w, i = (o / w) % h, ss = o / w / h;
    unsigned long long at = ((i + h - h / 2) % h) * w + (j + w - w / 2) % w;
    float acc = 0.f, part = 0.f, v = 0.f;
    for (unsigned long long cc = 0; cc < c; ++cc) {
        float2 q = z[((bi * c + cc) * s + ss) * h * w + at];
        float r = hypot_cr(__fmul_rn(q.x, inv), __fmul_rn(q.y, inv));
        if (c == 1) { v = r; break; }
        if (cc < 16) {
            acc = __fadd_rn(acc, __fmul_rn(r, r));
        } else {
            if (cc % 16 == 0) part = 0.f;
            part = __fadd_rn(part, __fmul_rn(r, r));
            if (cc % 16 == 15 || cc + 1 == c) acc = __fadd_rn(acc, part);
        }
    }
    if (c > 1) v = __fsqrt_rn(__fadd_rn(acc, e));
    keys[g] = __float_as_uint(v);
}

// scale = canon(clamp(lerp_torch(v0, v1, w), eps)); NaN when the item's keys hold a NaN.
extern "C" __global__ void kn_level(const unsigned* state, unsigned b, float w, float e,
                                    float* scale) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    const unsigned* st = state + 5 * s;
    float lv = RT_NAN_F;
    if (!st[4]) {
        float lo = __uint_as_float(st[0]), hi = __uint_as_float(st[2]);
        float d = __fsub_rn(hi, lo);
        lv = fabsf(w) < 0.5f ? __fmaf_rn(w, d, lo) : __fmaf_rn(__fsub_rn(w, 1.f), d, hi);
        if (lv < e) lv = e;
    }
    scale[s] = rt_canon(lv);
}

// normalize_kspace_robust: a real x / scale, a complex x * (1 / scale) in its dtype, each part
// canonical; under log the (pre, 2, post) pairs (real, magnitude with eps) or each complex value
// (hypot) times log1p(m) / max(m, eps). log1p: float64 rounded for float32, CUDA's for float64.
__device__ __forceinline__ float kn_log1p(float m) { return (float)log1p((double)m); }
__device__ __forceinline__ double kn_log1p(double m) { return log1p(m); }
template <typename T>
__device__ __forceinline__ T kn_q(T m, T e) {
    T f = kn_log1p(m);
    return f / (m != m ? m : (m < e ? e : m));
}
template <typename T>
__device__ void kn_div(const T* x, T* out, const float* scale, unsigned long long n,
                       unsigned long long b) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= b * n) return;
    out[g] = rt_canon(x[g] / (T)scale[g / n]);
}
template <typename T>
__device__ void kn_divlog(const T* x, T* out, const float* scale, unsigned long long pre,
                          unsigned long long post, T e, unsigned long long b) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= b * pre * post) return;
    unsigned long long j = g % post, p = g / post;  // p runs over (b, pre)
    unsigned long long at = 2 * p * post + j;
    T sc = (T)scale[p / pre];
    T re = rt_canon(x[at] / sc), im = rt_canon(x[at + post] / sc);
    T q = kn_q(sqrt(re * re + im * im + e), e);
    out[at] = rt_canon(re * q);
    out[at + post] = rt_canon(im * q);
}
__device__ __forceinline__ float kn_abs(float re, float im) { return hypot_cr(re, im); }
__device__ __forceinline__ double kn_abs(double re, double im) { return hypot64_cr(re, im); }
template <typename T, typename Z>
__device__ void kn_cmul(const Z* x, Z* out, const float* scale, unsigned long long n, unsigned log,
                        T e, unsigned long long b) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= b * n) return;
    T r = (T)1 / (T)scale[g / n];
    Z v = x[g];
    T re = rt_canon(v.x * r), im = rt_canon(v.y * r);
    if (log) {
        T q = kn_q(kn_abs(re, im), e);
        re = rt_canon(re * q);
        im = rt_canon(im * q);
    }
    v.x = re;
    v.y = im;
    out[g] = v;
}
#define KND(TAG, T, Z)                                                                           \
    extern "C" __global__ void kn_div_##TAG(const T* x, T* out, const float* scale,               \
                                            unsigned long long n, unsigned long long b) {         \
        kn_div<T>(x, out, scale, n, b);                                                          \
    }                                                                                            \
    extern "C" __global__ void kn_divlog_##TAG(const T* x, T* out, const float* scale,            \
                                               unsigned long long pre, unsigned long long post,   \
                                               T e, unsigned long long b) {                       \
        kn_divlog<T>(x, out, scale, pre, post, e, b);                                            \
    }                                                                                            \
    extern "C" __global__ void kn_cmul_##TAG(const Z* x, Z* out, const float* scale,              \
                                             unsigned long long n, unsigned log, T e,             \
                                             unsigned long long b) {                              \
        kn_cmul<T, Z>(x, out, scale, n, log, e, b);                                              \
    }
KND(f4, float, float2)
KND(f8, double, double2)
