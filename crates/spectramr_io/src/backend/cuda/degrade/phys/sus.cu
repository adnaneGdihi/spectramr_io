// ---- susceptibility (phys/sus.rs): torch's bicubic upsampling of the low-resolution normals
// (kernels/interp/bicubic.rs, bitwise: the same fused sums), the dipole field through the
// k-space multiplier, the per-sample peak of its real part, then the phase and dropout. ----

// torch's t0 w0 + t1 w1 + t2 w2 + t3 w3 as its build contracts it.
__device__ __forceinline__ float sum4f(const float* t, const float* w) {
    return __fmaf_rn(t[3], w[3], __fmaf_rn(t[2], w[2], __fmaf_rn(t[0], w[0], FM(t[1], w[1]))));
}

// chi as (chi, 0) per (sample, pixel); taps: ty[8 h] (four indices, four weights per row), then
// tx[8 w].
extern "C" __global__ void sc_chi(const float* z, const float* taps, u32 b, u32 hl, u32 wl,
                                  u32 h, u32 w, float2* k) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= (u64)b * hw) return;
    u32 s = (u32)(i / hw), p = (u32)(i % hw), oy = p / w, ox = p % w;
    const float* ty = taps + 8 * oy;
    const float* tx = taps + 8 * h + 8 * ox;
    const float* src = z + (u64)s * hl * wl;
    float rows[4], vals[4];
    for (int j = 0; j < 4; ++j) {
        const float* row = src + (u32)ty[j] * wl;
        for (int q = 0; q < 4; ++q) vals[q] = row[(u32)tx[q]];
        rows[j] = sum4f(vals, tx + 4);
    }
    k[i] = make_float2(sum4f(rows, ty + 4), 0.0f);
}

// The per-sample max |Re k| as float bits into `peak` (zeroed; NaN wins).
extern "C" __global__ void sc_peak(const float2* k, u64 hw, u64 total, u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) warp_max(peak + i / hw, __float_as_uint(fabsf(k[i].x)));
}

// out = (z cis(cp db)) clamp(exp(cd db^2), 0, 1), db = Re k / max(peak, 1e-8); a real x lifted.
extern "C" __global__ void sc_apply(const void* x, void* out, u32 real, const float2* k,
                                    const u32* peak, u32 c, u64 hw, u64 total, float cp, float cd) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / (hw * c);
    float pk = __uint_as_float(peak[s]);
    float top = (isnan(pk) || pk >= 1e-8f) ? pk : 1e-8f;
    float db = FD(k[s * hw + i % hw].x, top);
    float sn, cs;
    sincosf(FM(cp, db), &sn, &cs);
    float e = exp_f32(FM(cd, FM(db, db)));
    float keep = isnan(e) ? e : fminf(fmaxf(e, 0.0f), 1.0f);
    float2 z = real ? make_float2(((const float*)x)[i], 0.0f) : ((const float2*)x)[i];
    float2 y = make_float2(FS(FM(z.x, cs), FM(z.y, sn)), FA(FM(z.x, sn), FM(z.y, cs)));
    y = mul_real(y, keep);
    if (real)
        ((float*)out)[i] = rt_canon(hypot_cr(y.x, y.y));
    else
        ((float2*)out)[i] = rt_canon(y);
}
