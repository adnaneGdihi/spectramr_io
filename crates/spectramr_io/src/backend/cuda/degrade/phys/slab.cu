// ---- One-slice slab warps (phys/slab.rs): torch's scalar 3-D grid_sample on D = 1, border,
// align_corners (gs_slab of runtime/interp.cuh). ----

// slab_grid's in-plane coordinate: g + ((2 d) / s) m.
__device__ __forceinline__ float sl_coord(float g, float d, u32 n) {
    float s = (float)(n > 1 ? n - 1 : 1), m = n > 1 ? 1.0f : 0.0f;
    return FA(g, FM(FD(FM(2.0f, d), s), m));
}

// gradwarp_residual: d = sum_k c_k z^a y^b x^c (z = 0) over the order-2 and order-3 monomials in
// product(range(4), repeat=3) order, (neg (dy fy), neg (dx fx)) px, border; ax: y[h] then x[w].
extern "C" __global__ void gr_apply(const void* x, void* out, u32 real, const float* cs,
                                    const float* ax, u32 c, u32 h, u32 w, u64 total, float fy,
                                    float fx, float neg) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, q = i / hw;
    u32 s = (u32)(q / c), p = (u32)(i % hw);
    float yv = ax[p / w], xv = ax[h + p % w];
    const float* k3 = cs + 48 * s;
    float dy = 0.0f, dx = 0.0f;
    u32 k = 0;
    for (u32 a = 0; a < 4; ++a)
        for (u32 e = 0; e < 4; ++e)
            for (u32 f = 0; f < 4; ++f) {
                u32 o = a + e + f;
                if (o < 2 || o > 3) continue;
                float m = FM(FM(powi(0.0f, a), powi(yv, e)), powi(xv, f));
                dy = FA(dy, FM(k3[16 + k], m));
                dx = FA(dx, FM(k3[32 + k], m));
                ++k;
            }
    float gy = sl_coord(lin11(p / w, h), FM(neg, FM(dy, fy)), h);
    float gx = sl_coord(lin11(p % w, w), FM(neg, FM(dx, fx)), w);
    const void* src = real ? (const void*)((const float*)x + q * hw)
                           : (const void*)((const float2*)x + q * hw);
    float2 v = gs_slab(src, !real, h, w, gx, gy, true);
    if (real)
        ((float*)out)[i] = rt_canon(fabsf(v.x));
    else
        ((float2*)out)[i] = rt_canon(v);
}
