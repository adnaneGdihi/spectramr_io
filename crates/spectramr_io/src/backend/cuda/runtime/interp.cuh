#ifndef SPECTRAMR_INTERP_CUH
#define SPECTRAMR_INTERP_CUH
// Device twins of kernels/interp: torch's interpolate (bilinear.rs, bicubic.rs) and grid_sample
// (grid_sample.rs, grid_sample_rows.rs), every operation an explicit-rounding intrinsic in the
// host's order, so a value is the host's bit for bit. One owner for the fused stages
// (power_iter.cu, phys/geo.cu, phys/sus.cu, phys/slab.cu, degrade/kpose.cu, runtime/grid_tap.cu,
// subject/sim_warp.cu, subject/smart.cu) and the interp.cu kernels.

__device__ __forceinline__ float ip_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double ip_add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ float ip_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ double ip_sub(double a, double b) { return __dsub_rn(a, b); }
__device__ __forceinline__ float ip_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double ip_mul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ float ip_div(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ double ip_div(double a, double b) { return __ddiv_rn(a, b); }
__device__ __forceinline__ float ip_fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double ip_fma(double a, double b, double c) { return __fma_rn(a, b, c); }
// torch's `floorf` index (bilinear.rs `Lerp`): a double is rounded to float first.
__device__ __forceinline__ long long ip_floorf(float r) { return (long long)floorf(r); }
__device__ __forceinline__ long long ip_floorf(double r) { return (long long)floorf((float)r); }

// One output index's (i0, i1, l0, l1) of interpolate(mode="bilinear") (bilinear.rs `linear_taps`).
template <typename T>
__device__ __forceinline__ void ip_lin_tap(unsigned i, unsigned n_in, unsigned n_out, bool ac,
                                           unsigned* i0, unsigned* i1, T* l0, T* l1) {
    if (n_in == n_out) {
        *i0 = i;
        *i1 = i;
        *l0 = (T)1;
        *l1 = (T)0;
        return;
    }
    T r;
    if (ac) {
        T s = n_out > 1 ? ip_div((T)(n_in - 1), (T)(n_out - 1)) : (T)0;
        r = ip_mul(s, (T)i);
    } else {
        r = ip_fma(ip_div((T)n_in, (T)n_out), ip_add((T)i, (T)0.5), (T)-0.5);
        if (r < (T)0) r = (T)0;
    }
    long long f = ip_floorf(r), last = (long long)n_in - 1;
    unsigned a = (unsigned)(f < 0 ? 0 : (f < last ? f : last));
    T d = ip_sub(r, (T)a);
    T b = d < (T)0 ? (T)0 : (d > (T)1 ? (T)1 : d);
    *i0 = a;
    *i1 = a + ((long long)a < last ? 1 : 0);
    *l1 = b;
    *l0 = ip_sub((T)1, b);
}

// The bilinear value as torch's CPU kernels contract it (the small form when Ho + Wo <= 128).
template <typename T>
__device__ __forceinline__ T ip_lerp2(T v00, T v01, T v10, T v11, T a0, T a1, T b0, T b1,
                                      bool small) {
    if (small) {
        T acc = ip_fma(v00, ip_mul(a0, b0), ip_mul(v01, ip_mul(a0, b1)));
        return ip_fma(v11, ip_mul(a1, b1), ip_fma(v10, ip_mul(a1, b0), acc));
    }
    T t0 = ip_fma(v00, b0, ip_mul(v01, b1)), t1 = ip_fma(v10, b0, ip_mul(v11, b1));
    return ip_fma(t0, a0, ip_mul(t1, a1));
}

// torch's nearest source index (bilinear.rs `nearest_taps`; small: Ho + Wo <= 128).
__device__ __forceinline__ unsigned ip_nearest(unsigned i, unsigned n_in, unsigned n_out,
                                               bool small, bool dbl) {
    long long r;
    if (small && n_out == n_in) return i;
    if (small && (unsigned long long)n_out == 2ull * n_in) return i >> 1;
    if (!small && dbl)
        r = ip_floorf(__dmul_rn(__ddiv_rn((double)n_in, (double)n_out), (double)i));
    else
        r = ip_floorf(__fmul_rn((float)i, __fdiv_rn((float)n_in, (float)n_out)));
    long long last = n_in > 0 ? (long long)n_in - 1 : 0;
    return (unsigned)(r < last ? (r > 0 ? r : 0) : last);
}

// Keys' cubic weights, A = -0.75, as bicubic.rs fuses them.
__device__ __forceinline__ float ip_cc1(float x) {
    return __fadd_rn(__fmul_rn(__fmul_rn(__fmaf_rn(1.25f, x, -2.25f), x), x), 1.0f);
}
__device__ __forceinline__ float ip_cc2(float x) {
    return __fsub_rn(__fmul_rn(__fmaf_rn(__fmaf_rn(-0.75f, x, 3.75f), x, -6.0f), x), -3.0f);
}

// One output index's four (index, weight) taps of interpolate(mode="bicubic") (`axis_taps`).
__device__ __forceinline__ void ip_cubic_taps(unsigned i, unsigned n_in, unsigned n_out, bool ac,
                                              unsigned* ix, float* w) {
    float r;
    if (ac) {
        float s = n_out > 1 ? __fdiv_rn((float)(n_in - 1), (float)(n_out - 1)) : 0.0f;
        r = __fmul_rn(s, (float)i);
    } else {
        r = __fmaf_rn(__fdiv_rn((float)n_in, (float)n_out), __fadd_rn((float)i, 0.5f), -0.5f);
    }
    long long last = (long long)n_in - 1, i0 = (long long)floorf(r);
    if (i0 > last) i0 = last;
    float t = __fsub_rn(r, (float)i0);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    float u = __fsub_rn(1.0f, t);
    w[0] = ip_cc2(__fadd_rn(t, 1.0f));
    w[1] = ip_cc1(t);
    w[2] = ip_cc1(u);
    w[3] = ip_cc2(__fadd_rn(u, 1.0f));
    for (int j = 0; j < 4; ++j) {
        long long k = i0 - 1 + j;
        ix[j] = (unsigned)(k < 0 ? 0 : (k > last ? last : k));
    }
}

// torch's t0 w0 + t1 w1 + t2 w2 + t3 w3 as its build contracts it.
__device__ __forceinline__ float ip_sum4f(const float* t, const float* w) {
    return __fmaf_rn(t[3], w[3],
                     __fmaf_rn(t[2], w[2], __fmaf_rn(t[0], w[0], __fmul_rn(t[1], w[1]))));
}

// grid_sample 2-D: one axis's source coordinate, (g + 1) s or fma(g + 1, s, -0.5); border clamps
// a NaN to 0.
__device__ __forceinline__ float gs_src(float g, unsigned n, unsigned ac, unsigned border) {
    float x = ac ? __fmul_rn(__fadd_rn(g, 1.0f), __fdiv_rn((float)n - 1.0f, 2.0f))
                 : __fmaf_rn(__fadd_rn(g, 1.0f), __fdiv_rn((float)n, 2.0f), -0.5f);
    if (border) x = fminf(fmaxf(x, 0.0f), (float)n - 1.0f);
    return x;
}

// grid_sample 2-D's four taps of source point (x, y) in an h x w plane, torch's order (nw, ne, sw,
// se); a NaN fraction makes every output part `nanv`.
struct GsTaps {
    long long ix, iy;  // north-west tap
    bool v[4];         // inside the plane
    float w[4];
    bool nan;
    float nanv;
};

__device__ __forceinline__ GsTaps gs_taps(float x, float y, unsigned h, unsigned w) {
    GsTaps t;
    float xw = floorf(x), yn = floorf(y);
    float we = __fsub_rn(x, xw), ns = __fsub_rn(y, yn);
    t.nan = isnan(we) || isnan(ns);
    t.nanv = isnan(we) ? we : ns;
    float e = __fsub_rn(1.0f, we), s = __fsub_rn(1.0f, ns);
    t.ix = (long long)xw;
    t.iy = (long long)yn;
    for (int k = 0; k < 4; ++k) {
        long long cx = t.ix + (k & 1), cy = t.iy + (k >> 1);
        t.v[k] = cx >= 0 && cx < w && cy >= 0 && cy < h;
    }
    t.w[0] = __fmul_rn(s, e);
    t.w[1] = __fmul_rn(s, we);
    t.w[2] = __fmul_rn(ns, e);
    t.w[3] = __fmul_rn(ns, we);
    return t;
}

// One real part from its four taps (0 where outside), in torch's FMA order.
__device__ __forceinline__ float gs_mix(const GsTaps& t, float t0, float t1, float t2, float t3) {
    float v = __fmaf_rn(t1, t.w[1], __fmul_rn(t0, t.w[0]));
    return __fmaf_rn(t3, t.w[3], __fmaf_rn(t2, t.w[2], v));
}

// The bilinear value at grid point (gx, gy) of the complex plane `src` (h x w); `cplx` 0 reads a
// real plane (the imaginary part 0).
__device__ float2 gs_eval(const void* src, unsigned cplx, unsigned h, unsigned w, float gx,
                          float gy, unsigned ac, unsigned border) {
    GsTaps g = gs_taps(gs_src(gx, w, ac, border), gs_src(gy, h, ac, border), h, w);
    if (g.nan) return make_float2(g.nanv, g.nanv);
    float2 t[4];
    for (int k = 0; k < 4; ++k) {
        if (!g.v[k]) {
            t[k] = make_float2(0.0f, 0.0f);
        } else {
            unsigned long long at = (unsigned long long)(g.iy + (k >> 1)) * w + (g.ix + (k & 1));
            t[k] = cplx ? ((const float2*)src)[at] : make_float2(((const float*)src)[at], 0.0f);
        }
    }
    return make_float2(gs_mix(g, t[0].x, t[1].x, t[2].x, t[3].x),
                       gs_mix(g, t[0].y, t[1].y, t[2].y, t[3].y));
}

// grid_sample 3-D: torch's scalar `grid_sampler_compute_source_index` (`source_scalar`), border
// clamped with std::min/max (a NaN clamps to n - 1), then -100 for a non-finite or out-of-int value.
__device__ __forceinline__ float gs_src3(float g, unsigned n, bool ac, bool border) {
    float nf = (float)n, hi = __fsub_rn(nf, 1.0f);
    float x = ac ? __fmul_rn(__fdiv_rn(__fadd_rn(g, 1.0f), 2.0f), hi)
                 : __fdiv_rn(__fsub_rn(__fmul_rn(__fadd_rn(g, 1.0f), nf), 1.0f), 2.0f);
    if (border) {
        float lo = x < 0.0f ? 0.0f : x;
        x = lo < hi ? lo : hi;
    }
    if (!isfinite(x) || x > 2147483646.0f || x < -2147483648.0f) return -100.0f;
    return x;
}

// torch's 3-D trilinear rule (`Taps3`): the eight corners in its order (x fastest, then y, then z),
// each weight `(a * b) * c` in float32, a corner outside the volume skipped, the taps summed from 0.
// `src` is read at `i * si + j * sj + l * sl` (parts `P` adjacent), each value narrowed to float.
template <int P, typename S>
__device__ void gs_tri(const S* src, unsigned long long si, unsigned long long sj,
                       unsigned long long sl, unsigned w, unsigned h, unsigned d, float gx,
                       float gy, float gz, bool ac, bool border, float* acc) {
    float sxx = gs_src3(gx, w, ac, border), syy = gs_src3(gy, h, ac, border);
    float szz = gs_src3(gz, d, ac, border);
    long long x0 = (long long)floorf(sxx), y0 = (long long)floorf(syy), z0 = (long long)floorf(szz);
    float fx0 = (float)x0, fy0 = (float)y0, fz0 = (float)z0;
    float fx1 = (float)(x0 + 1), fy1 = (float)(y0 + 1), fz1 = (float)(z0 + 1);
    float wx = __fsub_rn(fx1, sxx), ex = __fsub_rn(sxx, fx0);
    float ny = __fsub_rn(fy1, syy), sy = __fsub_rn(syy, fy0);
    float tz = __fsub_rn(fz1, szz), bz = __fsub_rn(szz, fz0);
    for (int p = 0; p < P; ++p) acc[p] = 0.0f;
    for (int q = 0; q < 8; ++q) {
        long long ii = x0 + (q & 1), jj = y0 + ((q >> 1) & 1), ll = z0 + (q >> 2);
        float a = (q & 1) ? ex : wx, b = ((q >> 1) & 1) ? sy : ny, c = (q >> 2) ? bz : tz;
        float wt = __fmul_rn(__fmul_rn(a, b), c);
        if (ii < 0 || ii >= (long long)w || jj < 0 || jj >= (long long)h || ll < 0 ||
            ll >= (long long)d)
            continue;
        unsigned long long s = ii * si + jj * sj + ll * sl;
        for (int p = 0; p < P; ++p) acc[p] = __fadd_rn(acc[p], __fmul_rn((float)src[s + p], wt));
    }
}

// grid_sample 3-D on a one-slice slab (D = 1): any finite z is slice 0 at weight 1, so this is
// gs_tri's four z0 corners of the h x w plane `src` (complex, or real with a zero imaginary part).
__device__ __forceinline__ float2 gs_slab(const void* src, unsigned cplx, unsigned h, unsigned w,
                                          float gx, float gy, bool border) {
    float acc[2] = {0.0f, 0.0f};
    unsigned long long hw = (unsigned long long)h * w;
    if (cplx)
        gs_tri<2>((const float*)src, 2, 2ull * w, 2 * hw, w, h, 1, gx, gy, -1.0f, true, border, acc);
    else
        gs_tri<1>((const float*)src, 1, w, hw, w, h, 1, gx, gy, -1.0f, true, border, acc);
    return make_float2(acc[0], acc[1]);
}
#endif
