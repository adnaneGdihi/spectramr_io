
// ---- Affine (transforms/cuda/affine.rs), after elastic.cu (its rounding helpers) ----
// interp/run.rs for a point-map chain: per output scanline (item, j, k) the input continuous
// index at i = 0 and i = n0 through point -> chain -> cindex (af_lines), then per voxel
// ci = s + (i / n0) d and the sample of tf_elastic (linear or nearest), all in float64 in the
// host's order. g per item (AG doubles): origin, to_point, chain m, chain offset, to_index, skip.
#define AG 34
extern "C" __global__ void af_lines(const double* g, u32 nx, u32 ny, u32 nz, u32 nb,
                                    double* lines) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)nb * ny * nz) return;
    u64 item = t / ((u64)ny * nz);
    u32 j = (u32)((t / nz) % ny), k = (u32)(t % nz);
    const double* q = g + item * AG;
    double ci[2][3];
    for (int e = 0; e < 2; ++e) {
        double i = e ? (double)nx : 0.0, p[3], r[3];
        for (int a = 0; a < 3; ++a) p[a] = affine_row(q[a], q + 3 + 3 * a, i, (double)j, (double)k);
        for (int a = 0; a < 3; ++a)
            r[a] = __dadd_rn(affine_row(0.0, q + 12 + 3 * a, p[0], p[1], p[2]), q[21 + a]);
        cindex3(q, q + 24, r, ci[e]);
    }
    double* l = lines + 6 * t;
    for (int a = 0; a < 3; ++a) { l[a] = ci[0][a]; l[3 + a] = __dsub_rn(ci[1][a], ci[0][a]); }
}
// grid (voxel blocks, items): sample every channel at the scanline's index.
// mode: 0 nearest, 1 linear (af_sample_bs takes the cubic B-spline).
extern "C" __global__ void af_sample(const float* x, float* out, const double* g,
                                     const double* lines, const float* fill, const double* coef,
                                     u32 c, u32 nx, u32 ny, u32 nz, u32 mode) {
    (void)coef;
    u64 item = blockIdx.y, vol = (u64)nx * ny * nz;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= vol) return;
    const float* src = x + item * c * vol;
    float* dst = out + item * c * vol;
    if (g[item * AG + 33] != 0.0) {
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vol + t] = src[ch * vol + t];
        return;
    }
    u64 jk = t % ((u64)ny * nz);
    u32 i = (u32)(t / ((u64)ny * nz));
    const double* l = lines + 6 * (item * ny * nz + jk);
    double alpha = __ddiv_rn((double)i, (double)nx), ci[3];
    for (int a = 0; a < 3; ++a) ci[a] = __dadd_rn(l[a], __dmul_rn(alpha, l[3 + a]));
    const u32 n[3] = {nx, ny, nz};
    bool in = true;
    for (int a = 0; a < 3; ++a) in = in && ci[a] >= -0.5 && ci[a] < (double)n[a] - 0.5;
    if (!in) {
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vol + t] = rt_canon(fill[item * c + ch]);
        return;
    }
    if (mode == 0) {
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
// The cubic B-spline over `coef` (the prefiltered channels), as af_sample otherwise.
extern "C" __global__ void af_sample_bs(const float* x, float* out, const double* g,
                                        const double* lines, const float* fill,
                                        const double* coef, u32 c, u32 nx, u32 ny, u32 nz,
                                        u32 mode) {
    (void)mode;
    u64 item = blockIdx.y, vol = (u64)nx * ny * nz;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= vol) return;
    const float* src = x + item * c * vol;
    float* dst = out + item * c * vol;
    if (g[item * AG + 33] != 0.0) {
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vol + t] = src[ch * vol + t];
        return;
    }
    u64 jk = t % ((u64)ny * nz);
    u32 i = (u32)(t / ((u64)ny * nz));
    const double* l = lines + 6 * (item * ny * nz + jk);
    double alpha = __ddiv_rn((double)i, (double)nx), ci[3];
    for (int a = 0; a < 3; ++a) ci[a] = __dadd_rn(l[a], __dmul_rn(alpha, l[3 + a]));
    const u32 n[3] = {nx, ny, nz};
    bool in = true;
    for (int a = 0; a < 3; ++a) in = in && ci[a] >= -0.5 && ci[a] < (double)n[a] - 0.5;
    for (u32 ch = 0; ch < c; ++ch)
        dst[ch * vol + t] = in ? from_interp(bs_value(coef + (item * c + ch) * vol, ci, n))
                               : rt_canon(fill[item * c + ch]);
}
