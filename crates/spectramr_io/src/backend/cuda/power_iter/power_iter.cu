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

// z = ifftshift(k) per (H, W) plane, the input of the unnormalised inverse FFT.
extern "C" __global__ void pi_load(const float2* k, float2* z, u32 h, u32 w, u64 total) {
    u64 hw = (u64)h * w;
    FOR(i, total) {
        u64 pl = i / hw;
        u32 r = (u32)(i % hw);
        z[i] = k[pl * hw + (u64)ush(r / w, h) * w + ush(r % w, w)];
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

// The maps v_c = x_c s / den into out (B, C, H, W).
extern "C" __global__ void pi_final(const float2* z, const float* f, float2* out, u32 b, u32 c, u32 h,
                                    u32 w, float s, float eps) {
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
    }
}

// num_iter = 0: the start (B, H, W, C) transposed to (B, C, H, W).
extern "C" __global__ void pi_start_maps(const float2* v0, float2* out, u32 b, u32 c, u64 hw) {
    FOR(i, (u64)b * hw) {
        u64 bi = i / hw, p = i % hw;
        for (u32 ci = 0; ci < c; ++ci) out[(bi * c + ci) * hw + p] = v0[i * c + ci];
    }
}
