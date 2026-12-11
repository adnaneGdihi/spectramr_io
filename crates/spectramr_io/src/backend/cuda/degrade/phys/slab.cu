// ---- One-slice slab warps (phys/slab.rs): torch's scalar 3-D grid_sample on D = 1
// (grid_sample_rows.rs Taps3, align_corners): z = 0, so the four z0 corners in order, each
// product unfused and summed from 0; a non-finite source index reads nothing. ----

// grid_sampler_compute_source_index with align_corners, then safe_downgrade_to_int_range.
__device__ __forceinline__ float sl_src(float g, u32 n, u32 border) {
    float x = FM(FD(FA(g, 1.0f), 2.0f), (float)n - 1.0f);
    if (border) {
        float lo = x < 0.0f ? 0.0f : x, hi = (float)n - 1.0f;
        x = lo < hi ? lo : hi;
    }
    if (!isfinite(x) || x > 2147483646.0f || x < -2147483648.0f) return -100.0f;
    return x;
}

// The value at (gx, gy) of the plane `src` (complex, or real with a zero imaginary part).
__device__ float2 sl_eval(const void* src, u32 cplx, u32 h, u32 w, float gx, float gy, u32 border) {
    float x = sl_src(gx, w, border), y = sl_src(gy, h, border);
    long long x0 = (long long)floorf(x), y0 = (long long)floorf(y);
    float wx = FS((float)(x0 + 1), x), ex = FS(x, (float)x0);
    float ny = FS((float)(y0 + 1), y), sy = FS(y, (float)y0);
    float wt[4] = {FM(wx, ny), FM(ex, ny), FM(wx, sy), FM(ex, sy)};
    float a = 0.0f, b = 0.0f;
    for (int k = 0; k < 4; ++k) {
        long long cx = x0 + (k & 1), cy = y0 + (k >> 1);
        if (cx < 0 || cx >= w || cy < 0 || cy >= h) continue;
        u64 at = (u64)cy * w + cx;
        float2 v = cplx ? ((const float2*)src)[at] : make_float2(((const float*)src)[at], 0.0f);
        a = FA(a, FM(v.x, wt[k]));
        b = FA(b, FM(v.y, wt[k]));
    }
    return make_float2(a, b);
}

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
    float2 v = sl_eval(src, !real, h, w, gx, gy, 1);
    if (real)
        ((float*)out)[i] = fabsf(v.x);
    else
        ((float2*)out)[i] = v;
}

// gradient_scaling_drift, state p: z = the slab warp of x by (ey cy[y], ex cx[x]) px, zeros
// padding; e: (ey, ex) per sample of this state; ax: cy[h] then cx[w].
extern "C" __global__ void gd_warp(const float2* x, float2* z, const float* e, const float* ax,
                                   u32 c, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, q = i / hw;
    u32 s = (u32)(q / c), p = (u32)(i % hw);
    float gy = sl_coord(lin11(p / w, h), FM(e[2 * s], ax[p / w]), h);
    float gx = sl_coord(lin11(p % w, w), FM(e[2 * s + 1], ax[h + p % w]), w);
    z[i] = sl_eval(x + q * hw, 1, h, w, gx, gy, 0);
}

// Copies the lines of state p (lines[ky] == p, ky the centred row) of the unnormalised spectrum
// z into acc, times s.
extern "C" __global__ void gd_pick(const float2* z, float2* acc, const float* lines, float p,
                                   u32 h, u32 w, u64 total, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 ky = ch_ush((u32)(i % ((u64)h * w) / w), h);
    if (lines[ky] == p) acc[i] = make_float2(FM(z[i].x, s), FM(z[i].y, s));
}
