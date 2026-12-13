// Resample(antialias=True)'s smoothing (kernels::conv::recursive): ITK's recursive Gaussian
// along one axis of each (X, Y, Z) volume, one thread per line, float64 inside the line in the
// host's statement order (no contraction under -fmad=false), stored as float32. `acc` holds the
// causal pass in float64 so the anti-causal pass reads the untouched input; `x` and `out` are
// distinct buffers. Coefficients per item and pass: n[4], m[4], d[4], bn[4], bm[4] (20 doubles).

template <typename S>
__device__ void aa_line(const S* __restrict__ x, float* __restrict__ out,
                        double* __restrict__ acc, const double* __restrict__ f,
                        long long n, long long st, long long base) {
    const double n0 = f[0], n1 = f[1], n2 = f[2], n3 = f[3];
    const double m1 = f[4], m2 = f[5], m3 = f[6], m4 = f[7];
    const double d1 = f[8], d2 = f[9], d3 = f[10], d4 = f[11];
    const double bn1 = f[12], bn2 = f[13], bn3 = f[14], bn4 = f[15];
    const double bm1 = f[16], bm2 = f[17], bm3 = f[18], bm4 = f[19];
#define AT(i) ((double)x[base + (long long)(i) * st])
#define O(i) acc[base + (long long)(i) * st]
    double v = AT(0);
    double o0 = v * n0 + v * n1 + v * n2 + v * n3;
    double o1 = AT(1) * n0 + v * n1 + v * n2 + v * n3;
    double o2 = AT(2) * n0 + AT(1) * n1 + v * n2 + v * n3;
    double o3 = AT(3) * n0 + AT(2) * n1 + AT(1) * n2 + v * n3;
    o0 -= v * bn1 + v * bn2 + v * bn3 + v * bn4;
    o1 -= o0 * d1 + v * bn2 + v * bn3 + v * bn4;
    o2 -= o1 * d1 + o0 * d2 + v * bn3 + v * bn4;
    o3 -= o2 * d1 + o1 * d2 + o0 * d3 + v * bn4;
    O(0) = o0; O(1) = o1; O(2) = o2; O(3) = o3;
    double p1 = o3, p2 = o2, p3 = o1, p4 = o0;
    for (long long i = 4; i < n; i++) {
        double e = AT(i) * n0 + AT(i - 1) * n1 + AT(i - 2) * n2 + AT(i - 3) * n3;
        double r = e - (p1 * d1 + p2 * d2 + p3 * d3 + p4 * d4);
        O(i) = r;
        p4 = p3; p3 = p2; p2 = p1; p1 = r;
    }
    v = AT(n - 1);
    double s0 = v * m1 + v * m2 + v * m3 + v * m4;
    double s1 = AT(n - 1) * m1 + v * m2 + v * m3 + v * m4;
    double s2 = AT(n - 2) * m1 + AT(n - 1) * m2 + v * m3 + v * m4;
    double s3 = AT(n - 3) * m1 + AT(n - 2) * m2 + AT(n - 1) * m3 + v * m4;
    s0 -= v * bm1 + v * bm2 + v * bm3 + v * bm4;
    s1 -= s0 * d1 + v * bm2 + v * bm3 + v * bm4;
    s2 -= s1 * d1 + s0 * d2 + v * bm3 + v * bm4;
    s3 -= s2 * d1 + s1 * d2 + s0 * d3 + v * bm4;
    long long at = base + (n - 1) * st;
    out[at] = rt_canon((float)(acc[at] + s0));
    at -= st; out[at] = rt_canon((float)(acc[at] + s1));
    at -= st; out[at] = rt_canon((float)(acc[at] + s2));
    at -= st; out[at] = rt_canon((float)(acc[at] + s3));
    double w0 = s3, w1 = s2, w2 = s1, w3 = s0;
    for (long long i = n - 4; i >= 1; i--) {
        double e = AT(i) * m1 + AT(i + 1) * m2 + AT(i + 2) * m3 + AT(i + 3) * m4;
        double s = e - (w0 * d1 + w1 * d2 + w2 * d3 + w3 * d4);
        long long q = base + (i - 1) * st;
        out[q] = rt_canon((float)(acc[q] + s));
        w3 = w2; w2 = w1; w1 = w0; w0 = s;
    }
#undef AT
#undef O
}

// Grid: (line blocks, B * C rows). `lines` per volume of `vox` voxels, `n` along the axis of
// stride `st`; item `row / c` reads its coefficients at `f + 20 * (row / c)`.
#define AA(NAME, S)                                                                              \
    extern "C" __global__ void NAME(const S* x, float* out, double* acc, const double* f,         \
                                    unsigned c, long long vox, long long n, long long st,        \
                                    long long lines, unsigned per_item) {                        \
        long long l = (long long)blockIdx.x * blockDim.x + threadIdx.x;                          \
        if (l >= lines) return;                                                                  \
        long long row = blockIdx.y;                                                              \
        long long base = row * vox + (l / st) * n * st + l % st;                                 \
        aa_line<S>(x, out, acc, f + (long long)per_item * (row / c), n, st, base);               \
    }
AA(aa_pass, float)
AA(aa_pass_f8, double)
AA(aa_pass_i1, signed char)
AA(aa_pass_u1, unsigned char)
AA(aa_pass_i2, short)
AA(aa_pass_i4, int)
AA(aa_pass_i8, long long)
