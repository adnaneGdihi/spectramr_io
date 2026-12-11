// The k-space multiplier of degrade/kplan.rs on device batches (cuda/kplan.rs): one pass over the
// unnormalised FFT `src` (or the image itself) into `dst`, the factor read from the host table or
// rebuilt from the plan's few numbers with the host's float32 expression, unfused.

// Rust's f32::NAN / f64::NAN (NVRTC has no math.h macros).
#define F32_NAN __int_as_float(0x7fc00000)
#define F64_NAN __longlong_as_double(0x7ff8000000000000LL)

// Draw j of the stream's float32 uniform (rng/stream.rs `fill_uniform_f32`).
__device__ __forceinline__ float uniform_f32(u32 k0, u32 k1, u64 j) {
    u64 b = j >> 2;
    u32 c[4] = {(u32)b, (u32)(b >> 32), 3u, 0u};
    philox(c, k0, k1);
    return __fmul_rn((float)(c[j & 3] >> 8), 5.9604644775390625e-8f);
}

__device__ __forceinline__ float2 cis_f32(float phi) {
    float sn, cn;
    sincosf(phi, &sn, &cn);
    return make_float2(cn, sn);
}

// mode 0 real table, 1 complex table (per 0 line, 1 point, 2 column; `ps` one table per sample),
// 2 shift ramp (t: kx[w], d[lines]; phi = (kc kx) d), 3 pe/ro ramp (t: fy[h], fx[w], pe[B h],
// ro[B h]; phi = kc (fy pe + fx ro)), 4 Bernoulli (t: thr[h w]; kept when the uniform at
// `off + ky w + kx` is below thr, or inside rows [r0, r1) x cols [c0, c1)). `image`: no centring
// shift and no scale (the factor multiplies the image).
extern "C" __global__ void kp_mul(const float2* src, float2* dst, const float* t, u32 h, u32 w,
                                  u64 total, u32 per, u32 ps, u32 c, u32 mode, u32 image, float s,
                                  float kc, u64 seed, u64 off, u32 r0, u32 r1, u32 c0, u32 c1) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, p = i / hw, smp = p / c;
    u32 r = (u32)(i % hw);
    u32 ky = image ? r / w : ush(r / w, h), kx = image ? r % w : ush(r % w, w);
    float2 z = image ? src[i] : scale2(src[i], s);
    if (mode <= 1) {
        u64 n = per == 0 ? h : per == 1 ? hw : w;
        u64 at = per == 0 ? ky : per == 1 ? (u64)ky * w + kx : kx;
        if (ps) at += smp * n;
        dst[i] = mode == 0 ? mul_real(z, t[at]) : cmul(z, ((const float2*)t)[at]);
    } else if (mode == 2) {
        u64 line = ps ? smp * h + ky : ky;
        dst[i] = cmul(z, cis_f32(__fmul_rn(__fmul_rn(kc, t[kx]), t[w + line])));
    } else if (mode == 3) {
        u64 line = smp * h + ky, nl = (u64)h * (total / (hw * c));
        const float* pe = t + h + w;
        float a = __fmul_rn(t[ky], pe[line]), b = __fmul_rn(t[h + kx], pe[nl + line]);
        dst[i] = cmul(z, cis_f32(__fmul_rn(kc, __fadd_rn(a, b))));
    } else {
        u64 q = (u64)ky * w + kx;
        bool keep = (ky >= r0 && ky < r1 && kx >= c0 && kx < c1) ||
                    uniform_f32((u32)seed, (u32)(seed >> 32), off + q) < t[q];
        dst[i] = mul_real(z, keep ? 1.0f : 0.0f);
    }
}
