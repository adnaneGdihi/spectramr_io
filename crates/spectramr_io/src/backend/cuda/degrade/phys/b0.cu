// ---- b0 (phys/b0.rs): field_maps::poly2 on torch's linspace(-1, 1) in the host's float32 order,
// the squared forward differences with an exact per-sample peak, then one pass of
// z cis(pi f) exp(k g / max(peak, 1e-12)). ----

// linspace_f32(-1, 1, n)[i]: the two-sided fused form.
__device__ __forceinline__ float lin11(u32 i, u32 n) {
    if (n == 1) return -1.0f;
    float step = FD(2.0f, (float)(n - 1));
    return i < n / 2 ? __fmaf_rn(step, (float)i, -1.0f) : __fmaf_rn(-step, (float)(n - i - 1), 1.0f);
}

// c0 X^2 + c1 Y^2 + c2 X Y + c3 X + c4 Y + c5, left to right.
__device__ __forceinline__ float b0_poly(const float* c, u32 y, u32 x, u32 h, u32 w) {
    float Y = lin11(y, h), X = lin11(x, w);
    float a = FM(c[0], FM(X, X));
    a = FA(a, FM(c[1], FM(Y, Y)));
    a = FA(a, FM(FM(c[2], X), Y));
    a = FA(a, FM(c[3], X));
    a = FA(a, FM(c[4], Y));
    return FA(a, c[5]);
}

// g per (sample, pixel) into `g`, its per-sample max as float bits into `peak` (zeroed).
extern "C" __global__ void b0_grad(const float* coef, u32 b, u32 h, u32 w, float* g, u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= (u64)b * hw) return;
    u32 s = (u32)(i / hw), p = (u32)(i % hw), y = p / w, x = p % w;
    const float* c = coef + 6 * s;
    float f = b0_poly(c, y, x, h, w);
    float gy = y + 1 < h ? FS(b0_poly(c, y + 1, x, h, w), f) : 0.0f;
    float gx = x + 1 < w ? FS(b0_poly(c, y, x + 1, h, w), f) : 0.0f;
    float v = FA(FM(gy, gy), FM(gx, gx));
    g[i] = v;
    warp_max(peak + s, __float_as_uint(fabsf(v)));
}

// out = (z cis(pi f)) exp(k (g / den)), num_complex's product; a real x lifted, |y| out.
extern "C" __global__ void b0_apply(const void* x, void* out, u32 real, const float* coef,
                                    const float* g, const u32* peak, u32 c, u32 h, u32 w, u64 total,
                                    float k) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w;
    u32 s = (u32)(i / (hw * c)), p = (u32)(i % hw);
    float f = b0_poly(coef + 6 * s, p / w, p % w, h, w);
    float sn, cs;
    sincosf(FM(3.14159274101257324f, f), &sn, &cs);
    float pk = __uint_as_float(peak[s]);
    float den = (isnan(pk) || pk >= 1e-12f) ? pk : 1e-12f;
    float d = exp_f32(FM(k, FD(g[(u64)s * hw + p], den)));
    float2 z = real ? make_float2(((const float*)x)[i], 0.0f) : ((const float2*)x)[i];
    float2 y = make_float2(FS(FM(z.x, cs), FM(z.y, sn)), FA(FM(z.x, sn), FM(z.y, cs)));
    y = mul_real(y, d);
    if (real)
        ((float*)out)[i] = rt_canon(hypot_cr(y.x, y.y));
    else
        ((float2*)out)[i] = rt_canon(y);
}

// |x| of a real input (the lifted identity's magnitude).
extern "C" __global__ void ph_fabs(const float* x, float* out, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = rt_canon(fabsf(x[i]));
}

// concomitant_phase: out = z cis(coef (x^2 + y^2)), the axes from `ax` (y[h] then x[w]).
extern "C" __global__ void cc_apply(const void* x, void* out, u32 real, const float* ax, u32 h,
                                    u32 w, u64 total, float coef) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 p = (u32)(i % ((u64)h * w)), r = p / w, q = p % w;
    float yr = ax[r], xq = ax[h + q];
    float sn, cs;
    sincosf(FM(coef, FA(FM(xq, xq), FM(yr, yr))), &sn, &cs);
    float2 z = real ? make_float2(((const float*)x)[i], 0.0f) : ((const float2*)x)[i];
    float2 y = make_float2(FS(FM(z.x, cs), FM(z.y, sn)), FA(FM(z.x, sn), FM(z.y, cs)));
    if (real)
        ((float*)out)[i] = rt_canon(hypot_cr(y.x, y.y));
    else
        ((float2*)out)[i] = rt_canon(y);
}

// bias: f[s, y, x] = exp((scale cx[s, x]) cy[s, y]); tables cx[B w] then cy[B h].
extern "C" __global__ void bs_field(const float* t, u32 b, u32 h, u32 w, float scale, float,
                                    float, float* f) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= (u64)b * hw) return;
    u32 s = (u32)(i / hw), p = (u32)(i % hw);
    f[i] = exp_f32(FM(FM(scale, t[s * w + p % w]), t[b * w + s * h + p / w]));
}

// The twin's b1 gain sin(alpha clamp(1 + s cx cy, 0.3, 1.7)) / den on the same cosines; the
// clamp keeps a NaN, as f32::clamp.
extern "C" __global__ void bs_b1(const float* t, u32 b, u32 h, u32 w, float s, float alpha,
                                 float den, float* f) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= (u64)b * hw) return;
    u32 q = (u32)(i / hw), p = (u32)(i % hw);
    float v = FA(1.0f, FM(s, FM(t[q * w + p % w], t[b * w + q * h + p / w])));
    v = v < 0.3f ? 0.3f : (v > 1.7f ? 1.7f : v);
    f[i] = FD(sinf(FM(alpha, v)), den);
}
