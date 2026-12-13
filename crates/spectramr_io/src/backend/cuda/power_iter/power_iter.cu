// Power-iteration coil maps (coils/power_iter.rs), compiled by NVRTC at run time. Every float
// operation is written with an explicit-rounding intrinsic so no contraction moves a value off the
// host's: given the host's coil images, these kernels reproduce its arithmetic bit for bit.
typedef unsigned int u32;
typedef unsigned long long u64;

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

// Coil image of plane `pl` at pixel (y, x): the inverse FFT read at its fftshifted position, scaled.
__device__ __forceinline__ float2 xat(const float2* z, u64 pl, u32 y, u32 x, u32 h, u32 w, float s) {
    float2 v = z[pl * h * w + (u64)sh(y, h) * w + sh(x, w)];
    return make_float2(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
}

// The field's real plane of slice b at pixel p is f[b hw + p], its imaginary plane f[(B + b) hw + p].
extern "C" __global__ void pi_first(const float2* z, const float2* v0, float* f, u32 b, u32 c, u32 h,
                                    u32 w, float s) {
    u64 hw = (u64)h * w;
    FOR(i, (u64)b * hw) {
        u64 bi = i / hw, p = i % hw;
        u32 y = (u32)(p / w), x = (u32)(p % w);
        float ar = 0.0f, ai = 0.0f;
        for (u32 ci = 0; ci < c; ++ci) {
            float2 xv = xat(z, bi * c + ci, y, x, h, w, s), v = v0[i * c + ci];
            ar = __fadd_rn(ar, __fadd_rn(__fmul_rn(xv.x, v.x), __fmul_rn(xv.y, v.y)));
            ai = __fadd_rn(ai, __fsub_rn(__fmul_rn(xv.x, v.y), __fmul_rn(xv.y, v.x)));
        }
        f[i] = ar;
        f[(u64)b * hw + i] = ai;
    }
}

// scipy's correlate1d with equal weights `wt`, constant 0, along `axis` (2 columns, 1 rows) of
// (planes, h, w): NI_Correlate1D's symmetric loop for odd k, its general loop for even k, float64.
extern "C" __global__ void pi_corr(const float* src, float* dst, u32 planes, u32 h, u32 w, u32 axis,
                                   u32 k, double wt) {
    u64 hw = (u64)h * w;
    FOR(i, (u64)planes * hw) {
        u64 pl = i / hw;
        u32 r = (u32)(i % hw), y = r / w, x = r % w;
        long n = axis == 2 ? w : h, pos = axis == 2 ? x : y;
        u64 base = axis == 2 ? pl * hw + (u64)y * w : pl * hw + x, step = axis == 2 ? 1 : w;
        long s1 = k / 2, s2 = (long)k - s1 - 1;
#define AT(q) (((q) < 0 || (q) >= n) ? 0.0 : (double)src[base + (u64)(q) * step])
        double acc;
        if (k & 1) {
            acc = __dmul_rn(AT(pos), wt);
            for (long j = s1; j >= 1; --j) acc = __dadd_rn(acc, __dmul_rn(__dadd_rn(AT(pos - j), AT(pos + j)), wt));
        } else {
            acc = __dmul_rn(AT(pos + s2), wt);
            for (long j = 0; j < s1 + s2; ++j) acc = __dadd_rn(acc, __dmul_rn(AT(pos - s1 + j), wt));
        }
#undef AT
        dst[i] = __double2float_rn(acc);
    }
}

// x_c s of one coil.
__device__ __forceinline__ float2 times(float2 xv, float sr, float si) {
    return make_float2(__fsub_rn(__fmul_rn(xv.x, sr), __fmul_rn(xv.y, si)),
                       __fadd_rn(__fmul_rn(xv.x, si), __fmul_rn(xv.y, sr)));
}

// ||x s|| + eps of one pixel.
__device__ __forceinline__ float den_of(const float2* z, u64 bi, u32 c, u32 y, u32 x, u32 h, u32 w,
                                        float s, float sr, float si, float eps) {
    float acc = 0.0f;
    for (u32 ci = 0; ci < c; ++ci) {
        float2 v = times(xat(z, bi * c + ci, y, x, h, w, s), sr, si);
        acc = __fadd_rn(acc, __fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)));
    }
    return __fadd_rn(__fsqrt_rn(acc), eps);
}

// One step: inner = sum_c conj(x_c) (x_c s / den), over s in place (each thread owns its pixel).
extern "C" __global__ void pi_step(const float2* z, float* f, u32 b, u32 c, u32 h, u32 w, float s,
                                   float eps) {
    u64 hw = (u64)h * w;
    FOR(i, (u64)b * hw) {
        u64 bi = i / hw, p = i % hw;
        u32 y = (u32)(p / w), x = (u32)(p % w);
        float sr = f[i], si = f[(u64)b * hw + i];
        float d = den_of(z, bi, c, y, x, h, w, s, sr, si, eps);
        float ar = 0.0f, ai = 0.0f;
        for (u32 ci = 0; ci < c; ++ci) {
            float2 xv = xat(z, bi * c + ci, y, x, h, w, s), v = times(xv, sr, si);
            float ur = __fdiv_rn(v.x, d), ui = __fdiv_rn(v.y, d);
            ar = __fadd_rn(ar, __fadd_rn(__fmul_rn(xv.x, ur), __fmul_rn(xv.y, ui)));
            ai = __fadd_rn(ai, __fsub_rn(__fmul_rn(xv.x, ui), __fmul_rn(xv.y, ur)));
        }
        f[i] = ar;
        f[(u64)b * hw + i] = ai;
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

// The maps v_c = x_c s / den into out (B, C, H, W), unit-RSS normalised when `rss`.
extern "C" __global__ void pi_final(const float2* z, const float* f, float2* out, u32 b, u32 c, u32 h,
                                    u32 w, float s, float eps, u32 rss, float rss_eps) {
    u64 hw = (u64)h * w;
    FOR(i, (u64)b * hw) {
        u64 bi = i / hw, p = i % hw;
        u32 y = (u32)(p / w), x = (u32)(p % w);
        float sr = f[i], si = f[(u64)b * hw + i];
        float d = den_of(z, bi, c, y, x, h, w, s, sr, si, eps);
        for (u32 ci = 0; ci < c; ++ci) {
            float2 v = times(xat(z, bi * c + ci, y, x, h, w, s), sr, si);
            out[(bi * c + ci) * hw + p] = make_float2(__fdiv_rn(v.x, d), __fdiv_rn(v.y, d));
        }
        if (rss) unit_rss(out, bi * c * hw + p, hw, c, rss_eps);
    }
}

// num_iter = 0: the start (B, H, W, C) transposed to (B, C, H, W).
extern "C" __global__ void pi_start_maps(const float2* v0, float2* out, u32 b, u32 c, u64 hw) {
    FOR(i, (u64)b * hw) {
        u64 bi = i / hw, p = i % hw;
        for (u32 ci = 0; ci < c; ++ci) out[(bi * c + ci) * hw + p] = v0[i * c + ci];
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
    u64 n = (u64)ch * cw;
    FOR(i, (u64)b * n) {
        u64 bi = i / n, p = i % n;
        u32 y = r0 + (u32)(p / cw), x = c0 + (u32)(p % cw);
        float acc = 0.0f;
        for (u32 g = 0; g < c; g += 16) {
            float part = 0.0f;
            for (u32 ci = g; ci < c && ci < g + 16; ++ci) {
                float2 v = xat(z, bi * c + ci, y, x, h, w, s);
                float m = hypot_cr(v.x, v.y);
                part = __fadd_rn(part, __fmul_rn(m, m));
            }
            acc = g == 0 ? part : __fadd_rn(acc, part);
        }
        float r = __fdiv_rn(1.0f, __fadd_rn(__fsqrt_rn(acc), eps));
        for (u32 ci = 0; ci < c; ++ci) {
            float2 v = xat(z, bi * c + ci, y, x, h, w, s);
            crop[(bi * c + ci) * n + p] = make_float2(__fmul_rn(v.x, r), __fmul_rn(v.y, r));
        }
    }
}

// One output index's taps of interpolate(align_corners=False) (kernels/interp/bilinear.rs).
__device__ __forceinline__ void tap(u32 i, u32 n_in, u32 n_out, u32* i0, u32* i1, float* l0, float* l1) {
    if (n_in == n_out) { *i0 = i; *i1 = i; *l0 = 1.0f; *l1 = 0.0f; return; }
    float scale = __fdiv_rn((float)n_in, (float)n_out);
    float r = fmaf(scale, __fadd_rn((float)i, 0.5f), -0.5f);
    if (r < 0.0f) r = 0.0f;
    long long f = (long long)floorf(r), last = (long long)n_in - 1;
    u32 a = (u32)(f < last ? f : last);
    float d = __fsub_rn(r, (float)a);
    float b = d < 0.0f ? 0.0f : (d > 1.0f ? 1.0f : d);
    *i0 = a; *i1 = a + ((long long)a < last ? 1 : 0); *l1 = b; *l0 = __fsub_rn(1.0f, b);
}

// bilinear of one component as torch's CPU kernels contract it (the small form when Ho + Wo <= 128).
__device__ __forceinline__ float lerp2(float v00, float v01, float v10, float v11, float a0, float a1,
                                       float b0, float b1, bool small) {
    if (small) {
        float acc = fmaf(v00, __fmul_rn(a0, b0), __fmul_rn(v01, __fmul_rn(a0, b1)));
        return fmaf(v11, __fmul_rn(a1, b1), fmaf(v10, __fmul_rn(a1, b0), acc));
    }
    float t0 = fmaf(v00, b0, __fmul_rn(v01, b1)), t1 = fmaf(v10, b0, __fmul_rn(v11, b1));
    return fmaf(t0, a0, __fmul_rn(t1, a1));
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
        tap(y, ch, h, &y0, &y1, &a0, &a1);
        tap(x, cw, w, &x0, &x1, &b0, &b1);
        const float2* q = crop + pl * ch * cw;
        float2 v00 = q[y0 * cw + x0], v01 = q[y0 * cw + x1], v10 = q[y1 * cw + x0], v11 = q[y1 * cw + x1];
        out[i] = make_float2(lerp2(v00.x, v01.x, v10.x, v11.x, a0, a1, b0, b1, small),
                             lerp2(v00.y, v01.y, v10.y, v11.y, a0, a1, b0, b1, small));
    }
}
