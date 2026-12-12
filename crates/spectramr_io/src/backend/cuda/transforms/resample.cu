
// ---- Grid-to-grid resampling with the identity map (transforms/cuda/resample.rs) ----
// interp/run.rs with an empty chain: scanline ends point -> cindex (rs_lines), then per voxel
// ci = s + (i / n0) d, the default 0 outside, nearest or linear inside, as af_sample. Items have
// their own sizes; g per item (RG doubles): out origin, out to_point, in origin, in to_index,
// in size, out size, src offset, dst offset, line offset.
#define RG 33
extern "C" __global__ void rs_lines(const double* g, u32 nb, u64 most, double* lines) {
    (void)most;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, item = blockIdx.y;
    const double* q = g + item * RG;
    u64 ny = (u64)q[28], nz = (u64)q[29], nx = (u64)q[27];
    if (t >= ny * nz || item >= nb) return;
    u32 j = (u32)(t / nz), k = (u32)(t % nz);
    double ci[2][3];
    for (int e = 0; e < 2; ++e) {
        double i = e ? (double)nx : 0.0, p[3];
        for (int a = 0; a < 3; ++a) p[a] = affine_row(q[a], q + 3 + 3 * a, i, (double)j, (double)k);
        cindex3(q + 12, q + 15, p, ci[e]);
    }
    double* l = lines + 6 * ((u64)q[32] + t);
    for (int a = 0; a < 3; ++a) { l[a] = ci[0][a]; l[3 + a] = __dsub_rn(ci[1][a], ci[0][a]); }
}
// The interpolator's float64 cast into each pixel type (kernels/interp Pixel::from_interp:
// float32 clamps, float64 is exact, integers take Rust's saturating `as`, NaN to 0) and the
// nearest value's round trip (Pixel::nearest_out: float32 through from_interp, others as is).
template <typename T> __device__ __forceinline__ T rs_cast(double v);
#define RS_INT(T, LO, HI)                                                                        \
    template <> __device__ __forceinline__ T rs_cast<T>(double v) {                              \
        if (isnan(v)) return (T)0;                                                               \
        if (v <= (double)(LO)) return (T)(LO);                                                   \
        if (v >= (double)(HI)) return (T)(HI);                                                   \
        return (T)v;                                                                             \
    }
RS_INT(signed char, -128, 127)
RS_INT(unsigned char, 0, 255)
RS_INT(short, -32768, 32767)
RS_INT(int, -2147483647 - 1, 2147483647)
RS_INT(long long, -9223372036854775807LL - 1, 9223372036854775807LL)
template <> __device__ __forceinline__ float rs_cast<float>(double v) { return from_interp(v); }
template <> __device__ __forceinline__ double rs_cast<double>(double v) { return v; }
template <typename T> __device__ __forceinline__ T rs_near(T v) { return v; }
template <> __device__ __forceinline__ float rs_near<float>(float v) { return from_interp((double)v); }

template <typename T>
__device__ void rs_sample_t(const T* x, T* out, const double* g, const double* lines, u32 c,
                            u32 linear) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, item = blockIdx.y;
    const double* q = g + item * RG;
    const u32 n[3] = {(u32)q[24], (u32)q[25], (u32)q[26]};
    u64 ox = (u64)q[27], oy = (u64)q[28], oz = (u64)q[29];
    u64 vin = (u64)n[0] * n[1] * n[2], vout = ox * oy * oz;
    if (t >= vout) return;
    const T* src = x + (u64)q[30];
    T* dst = out + (u64)q[31];
    u64 jk = t % (oy * oz);
    u32 i = (u32)(t / (oy * oz));
    const double* l = lines + 6 * ((u64)q[32] + jk);
    double alpha = __ddiv_rn((double)i, (double)ox), ci[3];
    for (int a = 0; a < 3; ++a) ci[a] = __dadd_rn(l[a], __dmul_rn(alpha, l[3 + a]));
    bool in = true;
    for (int a = 0; a < 3; ++a) in = in && ci[a] >= -0.5 && ci[a] < (double)n[a] - 0.5;
    if (!in) {
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vout + t] = (T)0;
        return;
    }
    u64 s0 = (u64)n[1] * n[2], s1 = n[2];
    if (!linear) {
        u64 id[3];
        for (int a = 0; a < 3; ++a) {
            long long r = itk_round_d(ci[a]);
            r = r < 0 ? 0 : r;
            id[a] = (u64)r < n[a] - 1 ? (u64)r : n[a] - 1;
        }
        u64 at = id[0] * s0 + id[1] * s1 + id[2];
        for (u32 ch = 0; ch < c; ++ch) dst[ch * vout + t] = rs_near<T>(src[ch * vin + at]);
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
    u64 base = b[0] * s0 + b[1] * s1 + b[2];
    for (u32 ch = 0; ch < c; ++ch) {
        const T* v = src + ch * vin + base;
        double yv[2];
        for (int dk = 0; dk < (has[2] ? 2 : 1); ++dk) {
            double xv[2];
            for (int dj = 0; dj < (has[1] ? 2 : 1); ++dj) {
                const T* p = v + dj * s1 + dk;
                double g0 = (double)p[0];
                xv[dj] = has[0] ? lerp_d(g0, (double)p[s0], d[0]) : g0;
            }
            yv[dk] = has[1] ? lerp_d(xv[0], xv[1], d[1]) : xv[0];
        }
        double r = has[2] ? lerp_d(yv[0], yv[1], d[2]) : yv[0];
        dst[ch * vout + t] = rs_cast<T>(r);
    }
}
#define RS(NAME, T)                                                                              \
    extern "C" __global__ void NAME(const T* x, T* out, const double* g, const double* lines,     \
                                    u32 c, u32 linear) {                                         \
        rs_sample_t<T>(x, out, g, lines, c, linear);                                             \
    }
RS(rs_sample, float)
RS(rs_sample_f8, double)
RS(rs_sample_i1, signed char)
RS(rs_sample_u1, unsigned char)
RS(rs_sample_i2, short)
RS(rs_sample_i4, int)
RS(rs_sample_i8, long long)

// Resample's cubic B-spline: rs_sample_t's index and inside test, then bs_value over the
// prefiltered float64 coefficients `x` (bs_lift/bs_line, laid out as the source), cast as the
// host's T::from_interp. The `linear` argument keeps rs_sample's signature and is unused.
template <typename T>
__device__ void rs_bs_t(const double* x, T* out, const double* g, const double* lines, u32 c) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, item = blockIdx.y;
    const double* q = g + item * RG;
    const u32 n[3] = {(u32)q[24], (u32)q[25], (u32)q[26]};
    u64 ox = (u64)q[27], oy = (u64)q[28], oz = (u64)q[29];
    u64 vin = (u64)n[0] * n[1] * n[2], vout = ox * oy * oz;
    if (t >= vout) return;
    const double* src = x + (u64)q[30];
    T* dst = out + (u64)q[31];
    u64 jk = t % (oy * oz);
    u32 i = (u32)(t / (oy * oz));
    const double* l = lines + 6 * ((u64)q[32] + jk);
    double alpha = __ddiv_rn((double)i, (double)ox), ci[3];
    for (int a = 0; a < 3; ++a) ci[a] = __dadd_rn(l[a], __dmul_rn(alpha, l[3 + a]));
    bool in = true;
    for (int a = 0; a < 3; ++a) in = in && ci[a] >= -0.5 && ci[a] < (double)n[a] - 0.5;
    for (u32 ch = 0; ch < c; ++ch)
        dst[ch * vout + t] = in ? rs_cast<T>(bs_value(src + ch * vin, ci, n)) : (T)0;
}
#define RSB(NAME, T)                                                                             \
    extern "C" __global__ void NAME(const double* x, T* out, const double* g,                    \
                                    const double* lines, u32 c, u32 linear) {                    \
        (void)linear;                                                                            \
        rs_bs_t<T>(x, out, g, lines, c);                                                         \
    }
RSB(rs_bspline, float)
RSB(rs_bspline_f8, double)
RSB(rs_bspline_i1, signed char)
RSB(rs_bspline_u1, unsigned char)
RSB(rs_bspline_i2, short)
RSB(rs_bspline_i4, int)
RSB(rs_bspline_i8, long long)
