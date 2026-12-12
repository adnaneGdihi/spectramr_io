
// ---- Cubic B-spline (kernels/interp/prefilter.rs, sample.rs bspline), for affine.cu ----
// bs_lift: the float64 copy of every channel. bs_line: one thread per line of `axis`, the
// prefilter's gain, causal initialisation (truncated at `horizon`, or the closed mirror sum with
// the host's z^(n-1) as z2n0), causal and anticausal recursions, in the host's order.
extern "C" __global__ void bs_lift(const float* x, double* c, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) c[i] = (double)x[i];
}
// The host's Pixel::to_f64 of every other resampled dtype (Resample's B-spline prefilter).
#define BS_LIFT(NAME, T)                                                                         \
    extern "C" __global__ void NAME(const T* x, double* c, u64 total) {                          \
        u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;                                      \
        if (i < total) c[i] = (double)x[i];                                                      \
    }
BS_LIFT(bs_lift_f8, double)
BS_LIFT(bs_lift_i1, signed char)
BS_LIFT(bs_lift_u1, unsigned char)
BS_LIFT(bs_lift_i2, short)
BS_LIFT(bs_lift_i4, int)
BS_LIFT(bs_lift_i8, long long)
extern "C" __global__ void bs_line(double* c, u64 lines, u32 n, u64 inner, double z,
                                   u32 horizon, double z2n0) {
    u64 l = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= lines) return;
    double* s = c + (l / inner) * n * inner + l % inner;
#define S(p) s[(u64)(p) * inner]
    double c0 = __dmul_rn(__dmul_rn(1.0, __dsub_rn(1.0, z)), __dsub_rn(1.0, __ddiv_rn(1.0, z)));
    for (u32 p = 0; p < n; ++p) S(p) = __dmul_rn(S(p), c0);
    if (horizon < n) {
        double sum = S(0), zn = z;
        for (u32 p = 1; p < horizon; ++p) { sum = __dadd_rn(sum, __dmul_rn(zn, S(p))); zn = __dmul_rn(zn, z); }
        S(0) = sum;
    } else {
        double iz = __ddiv_rn(1.0, z), zn = z, z2n = z2n0;
        double sum = __dadd_rn(S(0), __dmul_rn(z2n, S(n - 1)));
        z2n = __dmul_rn(z2n, __dmul_rn(z2n, iz));
        for (u32 p = 1; p + 1 < n; ++p) {
            sum = __dadd_rn(sum, __dmul_rn(__dadd_rn(zn, z2n), S(p)));
            zn = __dmul_rn(zn, z);
            z2n = __dmul_rn(z2n, iz);
        }
        S(0) = __ddiv_rn(sum, __dsub_rn(1.0, __dmul_rn(zn, zn)));
    }
    for (u32 p = 1; p < n; ++p) S(p) = __dadd_rn(S(p), __dmul_rn(z, S(p - 1)));
    S(n - 1) = __dmul_rn(__ddiv_rn(z, __dsub_rn(__dmul_rn(z, z), 1.0)),
                         __dadd_rn(__dmul_rn(z, S(n - 2)), S(n - 1)));
    for (int p = (int)n - 2; p >= 0; --p) S(p) = __dmul_rn(z, __dsub_rn(S(p + 1), S(p)));
#undef S
}
__device__ __forceinline__ u64 bs_mirror(long long i, u32 n) {
    if (i >= 0 && i < (long long)n) return (u64)i;
    if (n == 1) return 0;
    long long p = 2 * ((long long)n - 1), r = ((i % p) + p) % p;
    return (u64)(r >= (long long)n ? p - r : r);
}
__device__ __forceinline__ void bs_support(double x, u32 n, double* w, u64* idx) {
    long long start = (long long)floorf(__double2float_rn(x)) - 1;
    double t = __dsub_rn(x, (double)(start + 1)), s6 = 1.0 / 6.0;
    double w3 = __dmul_rn(__dmul_rn(__dmul_rn(s6, t), t), t);
    double w0 = __dsub_rn(__dadd_rn(s6, __dmul_rn(__dmul_rn(0.5, t), __dsub_rn(t, 1.0))), w3);
    double w2 = __dsub_rn(__dadd_rn(t, w0), __dmul_rn(2.0, w3));
    w[0] = w0; w[2] = w2; w[3] = w3;
    w[1] = __dsub_rn(__dsub_rn(__dsub_rn(1.0, w0), w2), w3);
    for (int k = 0; k < 4; ++k) idx[k] = bs_mirror(start + k, n);
}
// The 64-term sum, axis 0 fastest, over one channel's coefficients.
__device__ double bs_value(const double* c, const double* ci, const u32* n) {
    double w[3][4];
    u64 id[3][4];
    for (int a = 0; a < 3; ++a) bs_support(ci[a], n[a], w[a], id[a]);
    double acc = 0.0;
    for (int p2 = 0; p2 < 4; ++p2)
        for (int p1 = 0; p1 < 4; ++p1)
            for (int p0 = 0; p0 < 4; ++p0) {
                double wt = __dmul_rn(__dmul_rn(__dmul_rn(1.0, w[0][p0]), w[1][p1]), w[2][p2]);
                acc = __dadd_rn(acc, __dmul_rn(wt, c[(id[0][p0] * n[1] + id[1][p1]) * n[2] + id[2][p2]]));
            }
    return acc;
}
