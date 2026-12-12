// ---- chemical_shift with a fat_fraction_map (phys/chem.rs): the image split, the fat part's
// readout ramp through k-space, the sum. ----

__device__ __forceinline__ u32 ch_ush(u32 i, u32 n) { u32 v = i + n / 2; return v >= n ? v - n : v; }

// out = x (1 - f), fat = x f (torch's complex-by-real products).
extern "C" __global__ void ch_split(const float2* x, float2* out, float2* fat, const float* f,
                                    u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float2 z = x[i];
    out[i] = mul_real(z, FS(1.0f, f[i]));
    fat[i] = mul_real(z, f[i]);
}

// The unnormalised spectrum times s, then the column factor at the centred kx.
extern "C" __global__ void ch_col(float2* k, const float2* t, u32 w, u64 hw, u64 total, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float2 z = make_float2(FM(k[i].x, s), FM(k[i].y, s)), m = t[ch_ush((u32)(i % hw % w), w)];
    k[i] = make_float2(FS(FM(z.x, m.x), FM(z.y, m.y)), FA(FM(z.x, m.y), FM(z.y, m.x)));
}

// out += fat as torch's a + alpha b.
extern "C" __global__ void ch_add(float2* out, const float2* fat, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float2 a = out[i], b = fat[i];
    out[i] = rt_canon(make_float2(FA(a.x, FS(b.x, FM(b.y, 0.0f))), FA(a.y, FA(FM(b.x, 0.0f), b.y))));
}
