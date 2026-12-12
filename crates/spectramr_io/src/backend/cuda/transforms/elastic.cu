// (Random)ElasticDeformation (kernels/interp/bspline_field.rs Field::map, run.rs, sample.rs):
// per output voxel the index becomes a point, the B-spline displacement is summed separably (axis
// 0, then 1, then 2, as the host sums it), the point becomes an input index and the channel is
// sampled (linear or nearest), every float64 step correctly rounded in the host's order, so the
// output is bitwise the host's. Per item `g` holds EG doubles: image origin, to_point, to_index;
// control origin, to_index, size; coefficient offset; skip. fill[item * c + ch] is the default.
#define EG 40
__device__ __forceinline__ long long itk_floor_d(double x) {
    return __double2ll_rn(__dsub_rn(__dmul_rn(2.0, x), 0.5)) >> 1;
}
__device__ __forceinline__ long long itk_round_d(double x) {
    return __double2ll_rn(__dadd_rn(__dmul_rn(2.0, x), 0.5)) >> 1;
}
__device__ __forceinline__ long long ulp_coord(double x) {
    long long b = __double_as_longlong(x);
    return b < 0 ? (long long)(0x8000000000000000ULL - (unsigned long long)b) : b;
}
__device__ __forceinline__ bool almost_equal(double x, double y) {
    if (fabs(__dsub_rn(x, y)) <= 0.1 * 2.220446049250313e-16) return true;
    if (signbit(x) != signbit(y) || isnan(x) || isnan(y)) return false;
    long long d = ulp_coord(x) - ulp_coord(y);
    return (d < 0 ? -d : d) <= 4;
}
__device__ __forceinline__ double kernel3(double u) {
    double a = fabs(u), s = __dmul_rn(u, u);
    if (a < 1.0)
        return __ddiv_rn(__dadd_rn(__dsub_rn(4.0, __dmul_rn(6.0, s)), __dmul_rn(__dmul_rn(3.0, s), a)), 6.0);
    if (a < 2.0)
        return __ddiv_rn(__dsub_rn(__dadd_rn(__dsub_rn(8.0, __dmul_rn(12.0, a)), __dmul_rn(6.0, s)),
                                   __dmul_rn(s, a)), 6.0);
    return 0.0;
}
// o + m idx (row r of a 3x3 at m), the host's `point` order.
__device__ __forceinline__ double affine_row(double o, const double* m, double i0, double i1, double i2) {
    return __dadd_rn(__dadd_rn(__dadd_rn(o, __dmul_rn(m[0], i0)), __dmul_rn(m[1], i1)), __dmul_rn(m[2], i2));
}
__device__ __forceinline__ void cindex3(const double* o, const double* m, const double* p, double* ci) {
    double v0 = __dsub_rn(p[0], o[0]), v1 = __dsub_rn(p[1], o[1]), v2 = __dsub_rn(p[2], o[2]);
    for (int r = 0; r < 3; ++r) ci[r] = affine_row(0.0, m + 3 * r, v0, v1, v2);
}
// Field::map: p plus the displacement, or p outside the valid region.
__device__ void bspline_map(const double* g, const double* coef, double* p) {
    double ci[3];
    cindex3(g + 21, g + 24, p, ci);
    long long st[3];
    double w[3][4];
    for (int j = 0; j < 3; ++j) {
        double mx = __dsub_rn(__dsub_rn(g[33 + j], 1.0), 1.0);
        if (almost_equal(ci[j], mx)) ci[j] = __longlong_as_double(__double_as_longlong(mx) - 6);
        else if (ci[j] >= mx || ci[j] < 1.0 || isnan(ci[j])) return;
        st[j] = itk_floor_d(__dsub_rn(__dadd_rn(ci[j], 0.5), 1.5));
        double x = __dsub_rn(ci[j], (double)st[j]);
        for (int k = 0; k < 4; ++k) { w[j][k] = kernel3(x); x = __dsub_rn(x, 1.0); }
    }
    u64 ny = (u64)g[34], nz = (u64)g[35];
    double out[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < 4; ++c) {
        u64 z = st[2] + c;
        double pc[3] = {0.0, 0.0, 0.0};
        for (int b = 0; b < 4; ++b) {
            double pb[3] = {0.0, 0.0, 0.0};
            for (int a = 0; a < 4; ++a) {
                const double* k = coef + ((((u64)st[0] + a) * ny + st[1] + b) * nz + z) * 3;
                for (int v = 0; v < 3; ++v) pb[v] = __dadd_rn(pb[v], __dmul_rn(w[0][a], __ldg(k + v)));
            }
            for (int v = 0; v < 3; ++v) pc[v] = __dadd_rn(pc[v], __dmul_rn(w[1][b], pb[v]));
        }
        for (int v = 0; v < 3; ++v) out[v] = __dadd_rn(out[v], __dmul_rn(w[2][c], pc[v]));
    }
    for (int v = 0; v < 3; ++v) p[v] = __dadd_rn(out[v], p[v]);
}
__device__ __forceinline__ float from_interp(double v) {
    if (v <= -3.4028234663852886e38) return -3.4028234663852886e38f;
    if (v >= 3.4028234663852886e38) return 3.4028234663852886e38f;
    return rt_canon(__double2float_rn(v));
}
// Pixel::nearest_out: the infinities clamped as from_interp does, a NaN moved with its bytes.
__device__ __forceinline__ float near_out(float v) { return v != v ? v : from_interp((double)v); }
__device__ __forceinline__ double lerp_d(double a, double b, double t) {
    return __dadd_rn(a, __dmul_rn(__dsub_rn(b, a), t));
}
extern "C" __global__ void tf_elastic(const float* x, float* out, const double* geo,
                                      const double* coef, const float* fill, u32 c, u32 nx,
                                      u32 ny, u32 nz, u32 linear) {
    u64 item = blockIdx.y, vol = (u64)nx * ny * nz;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= vol) return;
    const double* g = geo + item * EG;
    const float* src = x + item * c * vol;
    float* dst = out + item * c * vol;
    if (g[37] != 0.0) {
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vol + t] = src[ch * vol + t];
        return;
    }
    u32 k = (u32)(t % nz), j = (u32)((t / nz) % ny), i = (u32)(t / nz / ny);
    double p[3], ci[3];
    for (int r = 0; r < 3; ++r) p[r] = affine_row(g[r], g + 3 + 3 * r, (double)i, (double)j, (double)k);
    bspline_map(g, coef + (u64)g[36], p);
    cindex3(g, g + 12, p, ci);
    const u32 n[3] = {nx, ny, nz};
    bool in = true;
    for (int a = 0; a < 3; ++a) in = in && ci[a] >= -0.5 && ci[a] < (double)n[a] - 0.5;
    if (!in) {
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vol + t] = rt_canon(fill[item * c + ch]);
        return;
    }
    if (!linear) {
        u64 id[3];
        for (int a = 0; a < 3; ++a) {
            long long r = itk_round_d(ci[a]);
            r = r < 0 ? 0 : r;
            id[a] = (u64)r < n[a] - 1 ? (u64)r : n[a] - 1;
        }
        u64 at = (id[0] * ny + id[1]) * nz + id[2];
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vol + t] = near_out(src[ch * vol + at]);
        return;
    }
    u64 b[3];
    double d[3];
    bool has[3];
    for (int a = 0; a < 3; ++a) {
        long long base = itk_floor_d(ci[a]);
        base = base < 0 ? 0 : base;
        d[a] = __dsub_rn(ci[a], (double)base);
        b[a] = (u64)base < n[a] - 1 ? (u64)base : n[a] - 1;
        has[a] = d[a] > 0.0 && b[a] + 1 < n[a];
    }
    u64 s0 = (u64)ny * nz, s1 = nz, base = (b[0] * ny + b[1]) * nz + b[2];
    for (u32 ch = 0; ch < c; ++ch) {
        const float* v = src + ch * vol + base;
        double yv[2];
        for (int dk = 0; dk < (has[2] ? 2 : 1); ++dk) {
            double xv[2];
            for (int dj = 0; dj < (has[1] ? 2 : 1); ++dj) {
                const float* q = v + dj * s1 + dk;
                double g0 = (double)q[0];
                xv[dj] = has[0] ? lerp_d(g0, (double)q[s0], d[0]) : g0;
            }
            yv[dk] = has[1] ? lerp_d(xv[0], xv[1], d[1]) : xv[0];
        }
        double r = has[2] ? lerp_d(yv[0], yv[1], d[2]) : yv[0];
        dst[ch * vol + t] = from_interp(r);
    }
}

// Each (item, channel)'s minimum with a NaN winning (reduce::min's rule): pass 1 writes EP
// partials per row, pass 2 (one block per row) folds them into fill.
#define EP 64
__device__ __forceinline__ float min_nan(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : (b < a ? b : a));
}
struct MinNan {
    __device__ __forceinline__ float operator()(float a, float b) const { return min_nan(a, b); }
};
__device__ float block_min(float m) {
    __shared__ float sh[256];
    return block_fold(m, sh, MinNan());
}
extern "C" __global__ void tf_min_part(const float* x, float* part, u64 vol) {
    u64 row = blockIdx.y;
    const float* v = x + row * vol;
    float m = v[0];
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < vol; i += (u64)gridDim.x * blockDim.x)
        m = min_nan(m, v[i]);
    m = block_min(m);
    if (threadIdx.x == 0) part[row * EP + blockIdx.x] = m;
}
extern "C" __global__ void tf_min_fold(const float* part, float* fill) {
    float m = threadIdx.x < EP ? part[blockIdx.x * EP + threadIdx.x] : part[blockIdx.x * EP];
    m = block_min(m);
    if (threadIdx.x == 0) fill[blockIdx.x] = rt_canon(m);
}
