// Coil maps from coil images, compiled by NVRTC at run time: the load and the box filter of the
// power iteration (its steps are power_steps.cu), the unit-RSS step and the RSS maps. Every float
// operation is written with an explicit-rounding intrinsic so no contraction moves a value off the
// host's.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

// The centred FFT's shifts folded into indexing: ifft2c(k) at j is ifft(z) at sh(j), z[i] = k[ush(i)].
__device__ __forceinline__ u32 sh(u32 j, u32 n) { u32 v = j + (n + 1) / 2; return v >= n ? v - n : v; }
__device__ __forceinline__ u32 ush(u32 i, u32 n) { u32 v = i + n / 2; return v >= n ? v - n : v; }

#define FOR(i, total) for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < (total); \
                           i += (u64)blockDim.x * gridDim.x)

// clamp(m, lo, hi) of kernels/math/elementwise.rs: NaN passes through.
__device__ __forceinline__ float clamp_lo(float m, float lo) { return isnan(m) ? m : (m < lo ? lo : m); }
__device__ __forceinline__ float clamp_hi(float m, float hi) { return isnan(m) ? m : (m > hi ? hi : m); }

// log_rescale's inverse on one bin (kernels/norm/map.rs): k expm1(min(|k|, ceil)) / max(|k|, eps).
__device__ __forceinline__ float2 decompress(float2 v, float eps, float ceil) {
    float m = hypot_cr(v.x, v.y);
    float q = __fdiv_rn(expm1f(clamp_hi(m, ceil)), clamp_lo(m, eps));
    return make_float2(__fmul_rn(v.x, q), __fmul_rn(v.y, q));
}

// z = ifftshift(k) per (H, W) plane, the input of the unnormalised inverse FFT; bins outside the
// kept block [r0, r1) x [c0, c1) are zero (confine_to_acs), kept bins decompressed when `logd`.
extern "C" __global__ void pi_load(const float2* k, float2* z, u32 h, u32 w, u64 total, u32 r0,
                                   u32 r1, u32 c0, u32 c1, u32 logd, float eps, float ceil) {
    u64 hw = (u64)h * w;
    FOR(i, total) {
        u64 pl = i / hw;
        u32 r = (u32)(i % hw), sy = ush(r / w, h), sx = ush(r % w, w);
        float2 v = make_float2(0.0f, 0.0f);
        if (sy >= r0 && sy < r1 && sx >= c0 && sx < c1) {
            v = k[pl * hw + (u64)sy * w + sx];
            if (logd) v = decompress(v, eps, ceil);
        }
        z[i] = v;
    }
}

// Coil 0 of slice b at pixel (y, x): the inverse FFT at its fftshifted position. Coil c lies
// c h w further, so a coil loop adds h w and multiplies nothing.
__device__ __forceinline__ const float2* xfirst(const float2* z, u64 bi, u32 c, u32 y, u32 x, u32 h,
                                                u32 w) {
    return z + bi * c * h * w + (u64)sh(y, h) * w + sh(x, w);
}
// The scaled coil image at `q`.
__device__ __forceinline__ float2 xat(const float2* q, float s) {
    float2 v = *q;
    return make_float2(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
}

// scipy's correlate1d with equal weights `wt`, constant 0, along `axis` (2 columns, 1 rows) of
// (planes, h, w): NI_Correlate1D's symmetric loop for odd k, its general loop for even k, float64.
extern "C" __global__ void pi_corr(const float* src, float* dst, u32 planes, u32 h, u32 w, u32 axis,
                                   u32 k, double wt) {
    // Rows and columns repeat over the planes, so the position needs no plane index.
    int n = (int)(axis == 2 ? w : h), s1 = (int)k / 2, s2 = (int)k - s1 - 1;
    i64 step = axis == 2 ? 1 : w;
    FOR(i, (u64)planes * h * w) {
        int pos = (int)(axis == 2 ? i % w : (i / w) % h);
        const float *lo = src + i - s1 * step, *hi = src + i + s2 * step;
        // One unsigned comparison tests both ends of the line.
#define TAP(ptr, q) ((u32)(q) < (u32)n ? (double)*(ptr) : 0.0)
        double acc;
        if (k & 1) {
            acc = __dmul_rn((double)src[i], wt);
            for (int j = s1; j >= 1; --j, lo += step, hi -= step)
                acc = __dadd_rn(acc, __dmul_rn(__dadd_rn(TAP(lo, pos - j), TAP(hi, pos + j)), wt));
        } else {
            acc = __dmul_rn(TAP(hi, pos + s2), wt);
            for (int q = pos - s1; q < pos + s2; ++q, lo += step) acc = __dadd_rn(acc, __dmul_rn(TAP(lo, q), wt));
        }
#undef TAP
        dst[i] = __double2float_rn(acc);
    }
}

// unit_coil_rss of one pixel's maps in place (coils/combine.rs): |s| summed in squares over
// groups of 16 coils as reduce::rss_eps_threads, then each map times 1 / sqrt(sum + eps).
__device__ __forceinline__ void unit_rss(float2* out, u64 at, u64 hw, u32 c, float eps) {
    float acc = 0.0f;
    for (u32 g = 0; g < c; g += 16) {
        float part = 0.0f;
        for (u32 ci = g; ci < c && ci < g + 16; ++ci) {
            float m = hypot_cr(out[at + ci * hw].x, out[at + ci * hw].y);
            part = __fadd_rn(part, __fmul_rn(m, m));
        }
        acc = g == 0 ? part : __fadd_rn(acc, part);
    }
    float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(acc, eps)));
    for (u32 ci = 0; ci < c; ++ci) {
        float2 v = out[at + ci * hw];
        out[at + ci * hw] = make_float2(__fmul_rn(v.x, r), __fmul_rn(v.y, r));
    }
}

// unit_coil_rss of out (B, C, H W) in place, one thread per pixel.
extern "C" __global__ void pi_unit_rss(float2* out, u32 b, u32 c, u64 hw, float eps) {
    FOR(i, (u64)b * hw) unit_rss(out, (i / hw) * c * hw + i % hw, hw, c, eps);
}

// estimate_csm_rss (coils/csm_rss.rs): the crop [r0, r0 + ch) x [c0, c0 + cw) of the coil images,
// each over its coil RSS (groups of 16, as reduce::rss_threads) plus eps, into crop (B, C, ch, cw).
extern "C" __global__ void rss_crop(const float2* z, float2* crop, u32 b, u32 c, u32 h, u32 w, u32 r0,
                                    u32 c0, u32 ch, u32 cw, float s, float eps) {
    u64 n = (u64)ch * cw, hw = (u64)h * w;
    FOR(i, (u64)b * n) {
        u64 bi = i / n, p = i % n;
        u32 y = r0 + (u32)(p / cw), x = c0 + (u32)(p % cw);
        const float2* q = xfirst(z, bi, c, y, x, h, w);
        float acc = 0.0f;
        for (u32 g = 0; g < c; g += 16) {
            float part = 0.0f;
            for (u32 ci = g; ci < c && ci < g + 16; ++ci) {
                float2 v = xat(q + ci * hw, s);
                float m = hypot_cr(v.x, v.y);
                part = __fadd_rn(part, __fmul_rn(m, m));
            }
            acc = g == 0 ? part : __fadd_rn(acc, part);
        }
        float r = __fdiv_rn(1.0f, __fadd_rn(__fsqrt_rn(acc), eps));
        for (u32 ci = 0; ci < c; ++ci) {
            float2 v = xat(q + ci * hw, s);
            crop[(bi * c + ci) * n + p] = make_float2(__fmul_rn(v.x, r), __fmul_rn(v.y, r));
        }
    }
}

// The crop maps (planes, ch, cw) resized onto (planes, h, w), real and imaginary parts apart.
extern "C" __global__ void rss_up(const float2* crop, float2* out, u32 planes, u32 ch, u32 cw, u32 h,
                                  u32 w) {
    u64 hw = (u64)h * w;
    bool small = h + w <= 128;
    FOR(i, (u64)planes * hw) {
        u64 pl = i / hw;
        u32 y = (u32)((i % hw) / w), x = (u32)(i % w), y0, y1, x0, x1;
        float a0, a1, b0, b1;
        ip_lin_tap<float>(y, ch, h, false, &y0, &y1, &a0, &a1);
        ip_lin_tap<float>(x, cw, w, false, &x0, &x1, &b0, &b1);
        const float2* q = crop + pl * ch * cw;
        float2 v00 = q[y0 * cw + x0], v01 = q[y0 * cw + x1], v10 = q[y1 * cw + x0], v11 = q[y1 * cw + x1];
        out[i] = make_float2(ip_lerp2<float>(v00.x, v01.x, v10.x, v11.x, a0, a1, b0, b1, small),
                             ip_lerp2<float>(v00.y, v01.y, v10.y, v11.y, a0, a1, b0, b1, small));
    }
}
