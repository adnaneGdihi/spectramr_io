
// ---- cs_recon_artifacts (degrade/cuda/cs.rs) and the per-sample p99 level (levels.rs) ----
// |z| correctly rounded, ties to even: kernels/math/exact.rs::hypotf's float64 candidate, and
// for a candidate too close to a midpoint the exact comparison of a^2 + b^2 (an exact two-sum
// of exact squares) against the square of each neighbouring midpoint (25 bits, so exact).
__device__ int cs_cmp(double hi, double lo, double m2) {
    if (hi != m2) return hi > m2 ? 1 : -1;
    return lo > 0.0 ? 1 : (lo < 0.0 ? -1 : 0);
}
__device__ float hypot_cr(float a, float b) {
    if (isinf(a) || isinf(b)) return __int_as_float(0x7f800000);
    if (isnan(a) || isnan(b)) return __int_as_float(0x7fc00000);
    double p = __dmul_rn((double)a, (double)a), q = __dmul_rn((double)b, (double)b);
    double hi = __dadd_rn(p, q);
    double r = __dsqrt_rn(hi);
    if (r == 0.0) return 0.f;
    long long low = __double_as_longlong(r) & ((1LL << 29) - 1);
    if (r >= 1.1754943508222875e-38 && r <= 3.4028234663852886e38 && llabs(low - (1LL << 28)) > 4)
        return __double2float_rn(r);
    double bb = __dsub_rn(hi, p);
    double lo = __dadd_rn(__dsub_rn(p, __dsub_rn(hi, bb)), __dsub_rn(q, bb));
    float c = __double2float_rn(r);
    if (isinf(c)) c = 3.40282347e38f;
    float up = c == 3.40282347e38f ? __int_as_float(0x7f800000) : nextafterf(c, __int_as_float(0x7f800000));
    double mu = isinf(up) ? __dadd_rn((double)c, 0x1p103) : __dmul_rn(__dadd_rn((double)c, (double)up), 0.5);
    int k = cs_cmp(hi, lo, __dmul_rn(mu, mu));
    if (k > 0 || (k == 0 && (isinf(up) || (__float_as_uint(up) & 1u) == 0u))) return up;
    if (c > 0.f) {
        float dn = nextafterf(c, 0.f);
        double md = __dmul_rn(__dadd_rn((double)c, (double)dn), 0.5);
        k = cs_cmp(hi, lo, __dmul_rn(md, md));
        if (k < 0 || (k == 0 && (__float_as_uint(dn) & 1u) == 0u)) return dn;
    }
    return c;
}

// Keys |z| as float bits (non-negative: ordered as u32, NaN above +Inf), and per plane a flag
// for any non-finite part.
extern "C" __global__ void cs_keys(const float2* z, unsigned long long total, unsigned per_plane,
                                   unsigned* keys, unsigned* bad) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float2 v = z[i];
    keys[i] = __float_as_uint(hypot_cr(v.x, v.y));
    if (!isfinite(v.x) || !isfinite(v.y)) atomicOr(bad + i / per_plane, 1u);
}

// lam = scale floor_at(lerp_torch(v0, v1, w), 1e-12); NaN when the sample holds a NaN.
extern "C" __global__ void q_level(const unsigned* state, unsigned b, float w, float scale,
                                   float* lam) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    const unsigned* st = state + 5 * s;
    float lv;
    if (st[4]) {
        lv = __int_as_float(0x7fc00000);
    } else {
        float lo = __uint_as_float(st[0]), hi = __uint_as_float(st[2]);
        float d = __fsub_rn(hi, lo);
        lv = fabsf(w) < 0.5f ? __fmaf_rn(w, d, lo) : __fmaf_rn(__fsub_rn(w, 1.f), d, hi);
        if (lv < 1e-12f) lv = 1e-12f;
    }
    lam[s] = __fmul_rn(scale, lv);
}

// Planes stored column-major with rows in ifftshift order: (plane, column j, stored row q),
// q holding image row (q + hp / 2) % hp, so the centred ky transform is a plain contiguous FFT.
__device__ unsigned long long cs_at(unsigned long long p, unsigned i, unsigned j, unsigned hp,
                                    unsigned wp) {
    return (p * wp + j) * hp + (i + hp - hp / 2) % hp;
}
extern "C" __global__ void cs_pad(const float2* x, unsigned h, unsigned w, unsigned hp,
                                  unsigned wp, unsigned long long total, float2* X) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    unsigned long long hw = (unsigned long long)hp * wp, p = t / hw;
    unsigned i = (unsigned)((t % hw) / wp), j = (unsigned)(t % wp);
    unsigned si = i < h ? i : h - 1, sj = j < w ? j : w - 1;
    X[cs_at(p, i, j, hp, wp)] = x[(p * h + si) * w + sj];
}
__device__ float2 cs_mul_real(float2 z, float m) {
    return make_float2(__fsub_rn(__fmul_rn(z.x, m), __fmul_rn(z.y, 0.f)),
                       __fadd_rn(__fmul_rn(z.x, 0.f), __fmul_rn(z.y, m)));
}
// y = k mask (stored and kept as the measurement); munc is the mask in FFT order.
extern "C" __global__ void cs_mask(float2* X, float2* Y, const float* munc, unsigned hp,
                                   unsigned long long total) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    float2 v = cs_mul_real(X[t], munc[t % hp]);
    Y[t] = v;
    X[t] = v;
}
extern "C" __global__ void cs_scale(float2* X, float s, unsigned long long total) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    float2 v = X[t];
    X[t] = make_float2(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
}
// Data consistency: the measured lines replace the estimate's.
extern "C" __global__ void cs_dc(float2* X, const float2* Y, const float* munc, unsigned hp,
                                 unsigned long long total) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    if (munc[t % hp] != 0.f) X[t] = Y[t];
}

#define CS_S 0.70710677f
__device__ __forceinline__ float2 cs_pair(float2 a, float2 b, float sb) {
    float2 p = cs_mul_real(a, CS_S), q = cs_mul_real(b, sb);
    return make_float2(__fadd_rn(p.x, __fsub_rn(q.x, __fmul_rn(q.y, 0.f))),
                       __fadd_rn(p.y, __fadd_rn(__fmul_rn(q.x, 0.f), q.y)));
}
// One Haar level of the n x n top-left block of a T x T tile (row stride T), kernels/haar.rs's
// products and sums: rows = pairs of rows (down the columns), else pairs of columns.
// Fully unrolled, so for small tiles z and tmp stay in registers instead of local memory.
template <int T>
__device__ __forceinline__ void cs_level(float2* z, float2* tmp, int n, bool rows, bool inverse) {
#pragma unroll
    for (int a = 0; a < n; ++a)
#pragma unroll
        for (int b = 0; b < n; ++b) tmp[a * T + b] = z[a * T + b];
    int half = n / 2;
#pragma unroll
    for (int line = 0; line < n; ++line) {
#pragma unroll
        for (int k = 0; k < half; ++k) {
            int ia = inverse ? k : 2 * k, ib = inverse ? half + k : 2 * k + 1;
            int oa = inverse ? 2 * k : k, ob = inverse ? 2 * k + 1 : half + k;
            float2 va = rows ? tmp[ia * T + line] : tmp[line * T + ia];
            float2 vb = rows ? tmp[ib * T + line] : tmp[line * T + ib];
            float2 p = cs_pair(va, vb, CS_S), q = cs_pair(va, vb, -CS_S);
            if (rows) { z[oa * T + line] = p; z[ob * T + line] = q; }
            else { z[line * T + oa] = p; z[line * T + ob] = q; }
        }
    }
}
// Per 2^L x 2^L tile: scale by 1/hp (the inverse ky DFT's), the L-level Haar, the soft threshold
// of every coefficient but the coarse one, the inverse; tiles are independent, so in place.
template <int L>
__device__ __forceinline__ void cs_tile_body(float2* X, const float* lam, unsigned c, unsigned hp, unsigned wp,
                             float s, unsigned long long tiles) {
    const int T = 1 << L;
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tiles) return;
    unsigned tr = hp / T, tc = wp / T;
    unsigned long long per = (unsigned long long)tr * tc, p = t / per;
    // ti fastest: the planes are column-major, so neighbouring threads read one column's run.
    unsigned ti = (unsigned)(t % tr), tj = (unsigned)((t % per) / tr);
    float2 z[T * T], tmp[T * T];
#pragma unroll
    for (int b = 0; b < T; ++b)
#pragma unroll
        for (int a = 0; a < T; ++a) {
            float2 v = X[cs_at(p, ti * T + a, tj * T + b, hp, wp)];
            z[a * T + b] = make_float2(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
        }
#pragma unroll
    for (int l = 0; l < L; ++l) {
        cs_level<T>(z, tmp, T >> l, true, false);
        cs_level<T>(z, tmp, T >> l, false, false);
    }
    float thr = lam[p / c];
#pragma unroll
    for (int e = 1; e < T * T; ++e) {
        float2 v = z[e];
        float mag = hypot_cr(v.x, v.y);
        float f = mag > thr ? __fsub_rn(1.f, __fdiv_rn(thr, mag)) : 0.f;
        z[e] = cs_mul_real(v, f);
    }
#pragma unroll
    for (int l = L - 1; l >= 0; --l) {
        cs_level<T>(z, tmp, T >> l, false, true);
        cs_level<T>(z, tmp, T >> l, true, true);
    }
#pragma unroll
    for (int b = 0; b < T; ++b)
#pragma unroll
        for (int a = 0; a < T; ++a) X[cs_at(p, ti * T + a, tj * T + b, hp, wp)] = z[a * T + b];
}
#define CS_TILE(L) \
    extern "C" __global__ void cs_tile_l##L(float2* X, const float* lam, unsigned c, unsigned hp, \
                                            unsigned wp, float s, unsigned long long tiles) { \
        cs_tile_body<L>(X, lam, c, hp, wp, s, tiles); \
    }
CS_TILE(1)
CS_TILE(2)
CS_TILE(3)
CS_TILE(4)

// The crop back to (H, W); a plane with a non-finite input value is NaN throughout, as the
// whole-plane DFT makes it.
extern "C" __global__ void cs_crop(const float2* X, const unsigned* bad, unsigned h, unsigned w,
                                   unsigned hp, unsigned wp, unsigned long long total,
                                   float2* out) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    unsigned long long hw = (unsigned long long)h * w, p = t / hw;
    unsigned i = (unsigned)((t % hw) / w), j = (unsigned)(t % w);
    float nan = __int_as_float(0x7fc00000);
    out[t] = bad[p] ? make_float2(nan, nan) : X[cs_at(p, i, j, hp, wp)];
}
