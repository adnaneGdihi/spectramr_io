// ---- flow_ghosts and flow_voids (phys/flow.rs): the owner's seeded vessel discs, in float32. ----

// The disc map of sample s at pixel (y, x) from its eleven uniforms.
__device__ float fl_disc(const float* u, u32 h, u32 w, u32 y, u32 x) {
    float f = floorf(FM(u[0], 3.0f));
    u32 n = 1 + (u32)(f < 2.0f ? f : 2.0f);
    float side = (float)(h < w ? h : w), yf = (float)y, xf = (float)x;
    for (u32 k = 0; k < n; ++k) {
        const float* s = u + 1 + 3 * k;
        float cy = FM(FA(0.25f, FM(0.5f, s[0])), (float)h);
        float cx = FM(FA(0.25f, FM(0.5f, s[1])), (float)w);
        float r = fmaxf(FM(FA(0.04f, FM(0.04f, s[2])), side), 1.5f);
        float dy = FS(yf, cy), dx = FS(xf, cx);
        if (FA(FM(dy, dy), FM(dx, dx)) <= FM(r, r)) return 1.0f;
    }
    return 0.0f;
}

// f32::clamp(0, 1): a NaN stays NaN.
__device__ __forceinline__ float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

// The vessel value of element i: the given map (full shape) or the sample's disc.
__device__ __forceinline__ float fl_v(const float* map, const float* u, u32 c, u32 h, u32 w, u64 i) {
    if (map) return map[i];
    u64 hw = (u64)h * w;
    u32 s = (u32)(i / (hw * c)), p = (u32)(i % hw);
    return fl_disc(u + 11 * s, h, w, p / w, p % w);
}

// flow_ghosts, image: g = x clamp(V, 0, 1) into the scratch.
extern "C" __global__ void fl_split(const float2* x, float2* g, const float* map, const float* u,
                                    u32 c, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) g[i] = mul_real(x[i], clamp01(fl_v(map, u, c, h, w, i)));
}

// The unnormalised spectrum times s, then the sample's real line factor at the centred ky.
extern "C" __global__ void fl_line(float2* k, const float* m, u32 c, u32 h, u32 w, u64 total,
                                   float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w;
    u32 smp = (u32)(i / (hw * c)), ky = ch_ush((u32)(i % hw / w), h);
    k[i] = mul_real(make_float2(FM(k[i].x, s), FM(k[i].y, s)), m[(u64)smp * h + ky]);
}

// out = x + g (torch's a + alpha b).
extern "C" __global__ void fl_add(const float2* x, float2* out, const float2* g, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float2 a = x[i], b = g[i];
    out[i] = rt_canon(make_float2(FA(a.x, FS(b.x, FM(b.y, 0.0f))), FA(a.y, FA(FM(b.x, 0.0f), b.y))));
}

// flow_voids: the gain 1 - clamp(V, 0, 1) keep per element into f (full shape).
extern "C" __global__ void fl_gain(const float* map, const float* u, u32 c, u32 h, u32 w,
                                   u64 total, float keep, float* f) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) f[i] = FS(1.0f, FM(clamp01(fl_v(map, u, c, h, w, i)), keep));
}
