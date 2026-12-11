// ---- Warps (phys/geo.rs): torch's 2-D bilinear grid_sample (kernels/interp/grid_sample.rs,
// bitwise: border or zeros, align_corners, the fused tap chain) and b0_geometric_distortion's
// synthetic field. ----

// One axis's source coordinate: (g + 1) s, or fma(g + 1, s, -0.5); border clamps a NaN to 0.
__device__ __forceinline__ float gs_src(float g, u32 n, u32 ac, u32 border) {
    float x = ac ? FM(FA(g, 1.0f), FD((float)n - 1.0f, 2.0f))
                 : __fmaf_rn(FA(g, 1.0f), FD((float)n, 2.0f), -0.5f);
    if (border) x = fminf(fmaxf(x, 0.0f), (float)n - 1.0f);
    return x;
}

// The bilinear value at grid point (gx, gy) of the complex plane `src` (h x w); `cplx` 0 reads a
// real plane (the imaginary part 0).
__device__ float2 gs_eval(const void* src, u32 cplx, u32 h, u32 w, float gx, float gy, u32 ac,
                          u32 border) {
    float x = gs_src(gx, w, ac, border), y = gs_src(gy, h, ac, border);
    float xw = floorf(x), yn = floorf(y);
    float we = FS(x, xw), ns = FS(y, yn);
    if (isnan(we) || isnan(ns)) {
        float v = isnan(we) ? we : ns;
        return make_float2(v, v);
    }
    float e = FS(1.0f, we), s = FS(1.0f, ns);
    long long ix = (long long)xw, iy = (long long)yn;
    float wt[4] = {FM(s, e), FM(s, we), FM(ns, e), FM(ns, we)};
    float2 t[4];
    for (int k = 0; k < 4; ++k) {
        long long cx = ix + (k & 1), cy = iy + (k >> 1);
        if (cx < 0 || cx >= w || cy < 0 || cy >= h) {
            t[k] = make_float2(0.0f, 0.0f);
        } else {
            u64 at = (u64)cy * w + cx;
            t[k] = cplx ? ((const float2*)src)[at] : make_float2(((const float*)src)[at], 0.0f);
        }
    }
    float a = __fmaf_rn(t[1].x, wt[1], FM(t[0].x, wt[0]));
    float b = __fmaf_rn(t[1].y, wt[1], FM(t[0].y, wt[0]));
    return make_float2(__fmaf_rn(t[3].x, wt[3], __fmaf_rn(t[2].x, wt[2], a)),
                       __fmaf_rn(t[3].y, wt[3], __fmaf_rn(t[2].y, wt[2], b)));
}

// The polynomial part (geometric.rs::halbach_field): 0.05 c0 + 0.1 c1 X + 0.1 c2 Y + c3 X^2 +
// c4 Y^2 + 0.3 c5 X Y, as (f, 0).
extern "C" __global__ void bg_poly(const float* coef, u32 b, u32 h, u32 w, float2* f) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= (u64)b * hw) return;
    u32 s = (u32)(i / hw), p = (u32)(i % hw);
    const float* c = coef + 6 * s;
    float Y = lin11(p / w, h), X = lin11(p % w, w);
    float a = FM(c[0], 0.05f);
    a = FA(a, FM(FM(c[1], X), 0.1f));
    a = FA(a, FM(FM(c[2], Y), 0.1f));
    a = FA(a, FM(c[3], FM(X, X)));
    a = FA(a, FM(c[4], FM(Y, Y)));
    a = FA(a, FM(FM(FM(c[5], X), Y), 0.3f));
    f[i] = make_float2(a, 0.0f);
}

// Per sample (one 256-thread block each): f -= f32(sum_f64(f) / hw), the sum in a fixed tree.
extern "C" __global__ void bg_center(float2* f, u64 hw) {
    __shared__ double red[256];
    float2* g = f + (u64)blockIdx.x * hw;
    double acc = 0.0;
    for (u64 i = threadIdx.x; i < hw; i += 256) acc = DA(acc, (double)g[i].x);
    red[threadIdx.x] = acc;
    __syncthreads();
    for (u32 k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] = DA(red[threadIdx.x], red[threadIdx.x + k]);
        __syncthreads();
    }
    float mean = (float)__ddiv_rn(red[0], (double)hw);
    for (u64 i = threadIdx.x; i < hw; i += 256) g[i].x = FS(g[i].x, mean);
}

__device__ __forceinline__ float floor_peak(const u32* peak, u32 s) {
    float v = __uint_as_float(peak[s]);
    return (isnan(v) || v >= 1e-8f) ? v : 1e-8f;
}

// out = grid_sample(x, border, align_corners) on the grid pulled back by the field; a real x
// gives |value|.
extern "C" __global__ void bg_apply(const void* x, void* out, u32 real, const float2* f,
                                    const float2* nz, const u32* pa, const u32* pb, u32 c, u32 h,
                                    u32 w, u64 total, float pk, float sx, float sy, float gx,
                                    float gy) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, q = i / hw;
    u32 s = (u32)(q / c), p = (u32)(i % hw);
    u64 at = (u64)s * hw + p;
    float a = FM(FM(FD(f[at].x, floor_peak(pa, s)), pk), 0.8f);
    float bb = FM(FM(FD(nz[at].x, floor_peak(pb, s)), pk), 0.2f);
    float df = FA(a, bb);
    float ggx = FA(lin11(p % w, w), FM(FD(df, sx), gx));
    float ggy = FA(lin11(p / w, h), FM(FM(df, sy), gy));
    const void* src = real ? (const void*)((const float*)x + q * hw) : (const void*)((const float2*)x + q * hw);
    float2 v = gs_eval(src, !real, h, w, ggx, ggy, 1, 1);
    if (real)
        ((float*)out)[i] = fabsf(v.x);
    else
        ((float2*)out)[i] = v;
}
