// ---- imperfect_inversion and imperfect_fat_sat (phys/prep.rs): the residual added in phase. ----

// x + d u(x): a complex x by its unit phasor and torch's complex add; a real x as x + d sign(x)
// (1 at zero and NaN).
__device__ __forceinline__ void add_in_phase(const void* x, void* out, u32 real, u64 i, float d) {
    if (real) {
        float v = ((const float*)x)[i];
        ((float*)out)[i] = rt_canon(FA(v, FM(d, v < 0.0f ? -1.0f : 1.0f)));
        return;
    }
    float2 z = ((const float2*)x)[i];
    float2 u = unit_phasor(z);
    float2 b = mul_real(u, d);
    ((float2*)out)[i] = rt_canon(make_float2(FA(z.x, FS(b.x, FM(b.y, 0.0f))), FA(z.y, FA(FM(b.x, 0.0f), b.y))));
}

// imperfect_inversion: d = pd (|1 - gain e| - |1 - 2 e|), e = exp((1 / t1) (-ti)), the maps at
// their own extent (bm, cm) broadcast over (B, C).
extern "C" __global__ void pr_inversion(const void* x, void* out, u32 real, const float* t1,
                                        const float* pd, u32 b, u32 c, u64 hw, u32 bm, u32 cm,
                                        float gain, float neg_ti) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)b * c * hw) return;
    u64 q = i / hw, s = q / c, k = q % c;
    u64 at = ((bm > 1 ? s : 0) * cm + (cm > 1 ? k : 0)) * hw + i % hw;
    float e = exp_f32(FM(FD(1.0f, t1[at]), neg_ti));
    float d = FM(pd[at], FS(fabsf(FS(1.0f, FM(gain, e))), fabsf(FS(1.0f, FM(2.0f, e)))));
    add_in_phase(x, out, real, i, d);
}

// |x| keys of a real batch (float bits; NaN above +Inf).
extern "C" __global__ void pr_abs_keys(const float* x, u64 total, u32* keys) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) keys[i] = __float_as_uint(fabsf(x[i]));
}

// The washout 1 - exp(-(db0 / band)^2).
__device__ __forceinline__ float washout(float db0, float band) {
    float r = FD(db0, band);
    return FS(1.0f, exp_f32(-FM(r, r)));
}

// imperfect_fat_sat: d = fat wash. fat: the fat_map (full shape) or ff p99[plane] 0.5 (1 + s_fat)
// support; wash: of t b0_map (full shape) or of a s_b0 (the unit-peak field `sb0`).
extern "C" __global__ void pr_fat_sat(const void* x, void* out, u32 real, u32 c, u64 hw, u64 total,
                                      const float* fat_map, const float* b0_map, const float* sfat,
                                      const float* sb0, const float* lvl, const float* mag,
                                      const u32* peak, float ff, float a, float t, float band) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 q = i / hw, s = q / c, p = s * hw + i % hw;
    float fat;
    if (fat_map) {
        fat = fat_map[i];
    } else {
        float half = FM(0.5f, FA(1.0f, sfat[p]));
        fat = FM(FM(FM(ff, lvl[q]), half), sup_bit(mag[p], peak[s], 0.0f));
    }
    float w = b0_map ? washout(FM(t, b0_map[i]), band) : washout(FM(a, sb0[p]), band);
    add_in_phase(x, out, real, i, FM(fat, w));
}
