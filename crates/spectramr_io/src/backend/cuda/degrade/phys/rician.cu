// ---- physics_registry rician (phys/rician.rs): sigma from the p99 level, the device normals at
// the host's counters (bitwise), the Rician magnitude and the input's phase. ----

// Signed value-order keys of a real batch (NaN the largest key; per sample a NaN count, read as
// a flag).
extern "C" __global__ void rc_keys(const float* x, u64 per, u64 total, u32* keys, u32* nan) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = x[i];
    keys[i] = isnan(v) ? 0xffffffffu : fkey(v);
    warp_count(nan + i / per, isnan(v));
}

// sigma = scale floor_at(lerp_torch(v0, v1, w), 1e-12) of the signed keys the selection left.
extern "C" __global__ void rc_level(const u32* state, const u32* nan, u32 b, float w, float scale,
                                    float* sigma) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    float lv;
    if (nan[s]) {
        lv = RT_NAN_F;
    } else {
        float lo = funkey(state[5 * s]), hi = funkey(state[5 * s + 2]);
        float d = FS(hi, lo);
        lv = fabsf(w) < 0.5f ? __fmaf_rn(w, d, lo) : __fmaf_rn(FS(w, 1.0f), d, hi);
        if (lv < 1e-12f) lv = 1e-12f;
    }
    sigma[s] = FM(scale, lv);
}

// out = rician(|x|, a s, b s) with x's phase as unit_phasor (x / |x| in float64, the host's) or
// rician(x, ...) (real); a, b the stream's normals at s stride + offset + j.
extern "C" __global__ void rc_apply(const void* x, void* out, u32 real, u64 per, u64 total,
                                    const float* sigma, u64 seed, u64 stride, u64 o1, u64 o2) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / per, j = i % per;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    float a = normal_f32(k0, k1, s * stride + o1 + j), bb = normal_f32(k0, k1, s * stride + o2 + j);
    float sg = sigma[s];
    float m = real ? ((const float*)x)[i] : 0.0f;
    float2 z;
    if (!real) {
        z = ((const float2*)x)[i];
        m = hypot_cr(z.x, z.y);
    }
    float u = FA(m, FM(a, sg)), v = FM(bb, sg);
    float r = __fsqrt_rn(FA(FM(u, u), FM(v, v)));
    if (real) {
        ((float*)out)[i] = rt_canon(r);
    } else {
        float2 p = unit_phasor(z);
        ((float2*)out)[i] = rt_canon(make_float2(FM(r, p.x), FM(r, p.y)));
    }
}
