// The trilinear pull-backs of the simulation stages (B0 distortion, hardware unwarp).

// RandomB0Distortion: the host's `source_scalar` (align_corners, border) and 3-D trilinear taps;
// output voxel `(b, c, i, j, l)` of a `(B, C, W, H, D)` image (P parts per element) is sampled
// at `(lx[i] + 2 f_b[j, i] / sx * mx, ly[j], lz[l])` with the taps' float32 products and sum in
// torch's corner order. `tab`: the fields `(B, H, W)`, then `lx`, `ly`, `lz` at their offsets.
__device__ __forceinline__ float b0_src(float g, unsigned n) {
    float nf = (float)n, hi = __fsub_rn(nf, 1.0f);
    float x = __fmul_rn(__fdiv_rn(__fadd_rn(g, 1.0f), 2.0f), hi);
    float lo = x < 0.0f ? 0.0f : x;
    x = lo < hi ? lo : hi;
    if (!isfinite(x) || x > 2147483646.0f || x < -2147483648.0f) return -100.0f;
    return x;
}
// torch's 3-D trilinear rule (`Taps3`): the eight corners in its order (x fastest, then y, then z),
// each weight `(a * b) * c` in float32, a corner outside the volume skipped, the taps summed from 0.
// `src` is read at `i * si + j * sj + l * sl` (parts `P` adjacent), each value narrowed to float.
template <int P, typename S>
__device__ void tri(const S* src, unsigned long long si, unsigned long long sj,
                    unsigned long long sl, unsigned w, unsigned h, unsigned d, float gx, float gy,
                    float gz, float* acc) {
    float sxx = b0_src(gx, w), syy = b0_src(gy, h), szz = b0_src(gz, d);
    long long x0 = (long long)floorf(sxx), y0 = (long long)floorf(syy), z0 = (long long)floorf(szz);
    float fx0 = (float)x0, fy0 = (float)y0, fz0 = (float)z0;
    float fx1 = (float)(x0 + 1), fy1 = (float)(y0 + 1), fz1 = (float)(z0 + 1);
    float wx = __fsub_rn(fx1, sxx), ex = __fsub_rn(sxx, fx0);
    float ny = __fsub_rn(fy1, syy), sy = __fsub_rn(syy, fy0);
    float tz = __fsub_rn(fz1, szz), bz = __fsub_rn(szz, fz0);
    for (int p = 0; p < P; ++p) acc[p] = 0.0f;
    for (int q = 0; q < 8; ++q) {
        long long ii = x0 + (q & 1), jj = y0 + ((q >> 1) & 1), ll = z0 + (q >> 2);
        float a = (q & 1) ? ex : wx, b = ((q >> 1) & 1) ? sy : ny, c = (q >> 2) ? bz : tz;
        float wt = __fmul_rn(__fmul_rn(a, b), c);
        if (ii < 0 || ii >= (long long)w || jj < 0 || jj >= (long long)h || ll < 0 ||
            ll >= (long long)d)
            continue;
        unsigned long long s = ii * si + jj * sj + ll * sl;
        for (int p = 0; p < P; ++p) acc[p] = __fadd_rn(acc[p], __fmul_rn((float)src[s + p], wt));
    }
}
template <int P>
__device__ void b0_body(const float* x, float* y, const float* tab, unsigned c, unsigned w,
                        unsigned h, unsigned d, unsigned lxo, unsigned lyo, unsigned lzo,
                        unsigned long long n) {
    unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (t >= n) return;
    unsigned l = t % d, j = (t / d) % h, i = (t / ((unsigned long long)d * h)) % w;
    unsigned long long bc = t / ((unsigned long long)d * h * w), k = bc / c;
    float fv = tab[(k * h + j) * w + i];
    float sx = (float)((w > 2 ? w : 2) - 1), mx = w > 1 ? 1.0f : 0.0f;
    float sy = (float)((h > 2 ? h : 2) - 1), my = h > 1 ? 1.0f : 0.0f;
    float sz = (float)((d > 2 ? d : 2) - 1), mz = d > 1 ? 1.0f : 0.0f;
    float gx = __fadd_rn(tab[lxo + i], __fmul_rn(__fdiv_rn(__fmul_rn(2.0f, fv), sx), mx));
    float gy = __fadd_rn(tab[lyo + j], __fmul_rn(__fdiv_rn(0.0f, sy), my));
    float gz = __fadd_rn(tab[lzo + l], __fmul_rn(__fdiv_rn(0.0f, sz), mz));
    const float* src = x + bc * (unsigned long long)w * h * d * P;
    float acc[P];
    tri<P>(src, (unsigned long long)h * d * P, (unsigned long long)d * P, P, w, h, d, gx, gy, gz,
           acc);
    for (int p = 0; p < P; ++p) y[t * P + p] = rt_canon(acc[p]);
}
extern "C" __global__ void b0_warp_f4(const float* x, float* y, const float* tab, unsigned c,
                                      unsigned w, unsigned h, unsigned d, unsigned lxo,
                                      unsigned lyo, unsigned lzo, unsigned long long n) {
    b0_body<1>(x, y, tab, c, w, h, d, lxo, lyo, lzo, n);
}
extern "C" __global__ void b0_warp_c8(const float* x, float* y, const float* tab, unsigned c,
                                      unsigned w, unsigned h, unsigned d, unsigned lxo,
                                      unsigned lyo, unsigned lzo, unsigned long long n) {
    b0_body<2>(x, y, tab, c, w, h, d, lxo, lyo, lzo, n);
}

// HardwareUnwarp: the host's float64 field (`hardware_field`) per voxel. `hb` holds per block
// `(n_mono, n_b, poly, coeff, exps, mult)` offsets; each block has 12 derivative tables (3 gradient
// then 9 Hessian, row-major), each `n_mono` exponent triples and multipliers.
#define HU_TOP 16
__device__ double hu_contract(const int* hb, const double* hf, const unsigned* he, int blk,
                              int table, const double (*pw)[HU_TOP + 1]) {
    const int* b = hb + 6 * blk;
    int nm = b[0], nb = b[1];
    const double* poly = hf + b[2];
    const double* coef = hf + b[3];
    const unsigned* ex = he + b[4] + 3 * nm * table;
    const double* mu = hf + b[5] + nm * table;
    double acc = 0.0;
    for (int k = 0; k < nb; ++k) {
        double g = 0.0;
        for (int m = 0; m < nm; ++m) {
            double mono = __dmul_rn(__dmul_rn(pw[0][ex[3 * m]], pw[1][ex[3 * m + 1]]), pw[2][ex[3 * m + 2]]);
            g = __dadd_rn(g, __dmul_rn(poly[k * nm + m], __dmul_rn(mono, mu[m])));
        }
        acc = __dadd_rn(acc, __dmul_rn(coef[k], g));
    }
    return acc;
}
__device__ void hu_powers(const double* p, int top, double (*pw)[HU_TOP + 1]) {
    for (int a = 0; a < 3; ++a)
        for (int e = 0; e <= top; ++e) pw[a][e] = pow(p[a], (double)e);
}
__device__ double hu_det3(const double m[3][3]) {
    double a = __dsub_rn(__dmul_rn(m[1][1], m[2][2]), __dmul_rn(m[1][2], m[2][1]));
    double b = __dsub_rn(__dmul_rn(m[1][0], m[2][2]), __dmul_rn(m[1][2], m[2][0]));
    double c = __dsub_rn(__dmul_rn(m[1][0], m[2][1]), __dmul_rn(m[1][1], m[2][0]));
    return __dadd_rn(__dsub_rn(__dmul_rn(m[0][0], a), __dmul_rn(m[0][1], b)), __dmul_rn(m[0][2], c));
}
// One voxel `v` of item `k`: the offset `x - r` into `disp` `(B, 3, I, J, K)` (T), the grid point
// `(g2, g1, g0)` and the Jacobian factor into `grid` / `jac`. `geo` per item: lin (9), t (3), inv (9).
template <typename T>
__device__ void hu_field_body(const int* hb, const double* hf, const unsigned* he, int nblk,
                              int top, int jac_on, const double* geo, const double* center,
                              unsigned ni, unsigned nj, unsigned nk, T* disp, float* grid,
                              double* jac, unsigned long long n) {
    unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (t >= n) return;
    unsigned long long nv = (unsigned long long)ni * nj * nk, v = t % nv, k = t / nv;
    const double* g = geo + 21 * k;
    double idx[3] = {(double)(v / ((unsigned long long)nj * nk)), (double)((v / nk) % nj), (double)(v % nk)};
    double r[3], x[3], pw[3][HU_TOP + 1];
    for (int q = 0; q < 3; ++q) {
        double s = __dadd_rn(__dadd_rn(__dmul_rn(idx[0], g[3 * q]), __dmul_rn(idx[1], g[3 * q + 1])),
                             __dmul_rn(idx[2], g[3 * q + 2]));
        r[q] = __dsub_rn(__dadd_rn(s, g[9 + q]), center[q]);
        x[q] = r[q];
    }
    for (int it = 0; it < 6; ++it) {
        hu_powers(x, top, pw);
        double f[3] = {0.0, 0.0, 0.0};
        for (int bl = 0; bl < nblk; ++bl)
            for (int a = 0; a < 3; ++a) f[a] = __dadd_rn(f[a], hu_contract(hb, hf, he, bl, a, pw));
        for (int a = 0; a < 3; ++a) x[a] = __dsub_rn(r[a], f[a]);
    }
    double det = 1.0;
    if (jac_on) {
        hu_powers(x, top, pw);
        double m[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (int bl = 0; bl < nblk; ++bl)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    m[i][j] = __dadd_rn(m[i][j], hu_contract(hb, hf, he, bl, 3 + 3 * i + j, pw));
        for (int i = 0; i < 3; ++i) m[i][i] = __dadd_rn(m[i][i], 1.0);
        det = __ddiv_rn(1.0, hu_det3(m));
    }
    double f[3] = {__dsub_rn(x[0], r[0]), __dsub_rn(x[1], r[1]), __dsub_rn(x[2], r[2])};
    unsigned ext[3] = {ni - 1, nj - 1, nk - 1};
    for (int q = 0; q < 3; ++q) {
        disp[(k * 3 + q) * nv + v] = rt_canon((T)f[q]);
        double off = __dadd_rn(__dadd_rn(__dmul_rn(f[0], g[12 + 3 * q]), __dmul_rn(f[1], g[13 + 3 * q])),
                               __dmul_rn(f[2], g[14 + 3 * q]));
        double gq = __dsub_rn(__ddiv_rn(__dmul_rn(2.0, __dadd_rn(idx[q], off)), (double)ext[q]), 1.0);
        grid[3 * t + 2 - q] = __double2float_rn(gq);
    }
    jac[t] = det;
}
extern "C" __global__ void hu_field_f4(const int* hb, const double* hf, const unsigned* he, int nblk,
                                       int top, int jac_on, const double* geo, const double* center,
                                       unsigned ni, unsigned nj, unsigned nk, float* disp,
                                       float* grid, double* jac, unsigned long long n) {
    hu_field_body(hb, hf, he, nblk, top, jac_on, geo, center, ni, nj, nk, disp, grid, jac, n);
}
extern "C" __global__ void hu_field_f8(const int* hb, const double* hf, const unsigned* he, int nblk,
                                       int top, int jac_on, const double* geo, const double* center,
                                       unsigned ni, unsigned nj, unsigned nk, double* disp,
                                       float* grid, double* jac, unsigned long long n) {
    hu_field_body(hb, hf, he, nblk, top, jac_on, geo, center, ni, nj, nk, disp, grid, jac, n);
}
// The pull-back of `x` `(B, C, I, J, K)` (P parts, sampled in float32) at the item's grid, times
// the voxel's factor: float32 as `v * (float)det`, float64 as `(double)v * det`.
template <int P, typename S>
__device__ void hu_pull(const S* x, S* y, const float* grid, const double* jac, int jac_on,
                        unsigned c, unsigned ni, unsigned nj, unsigned nk, unsigned long long n) {
    unsigned long long t = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (t >= n) return;
    unsigned long long nv = (unsigned long long)ni * nj * nk, v = t % nv, bc = t / nv, k = bc / c;
    unsigned long long gv = k * nv + v;
    float acc[P];
    tri<P>(x + bc * nv * P, P, (unsigned long long)nk * P, (unsigned long long)nj * nk * P, nk, nj,
           ni, grid[3 * gv], grid[3 * gv + 1], grid[3 * gv + 2], acc);
    for (int p = 0; p < P; ++p) {
        if (sizeof(S) == 4)
            y[t * P + p] = rt_canon(jac_on ? (S)__fmul_rn(acc[p], __double2float_rn(jac[gv])) : (S)acc[p]);
        else
            y[t * P + p] = rt_canon(jac_on ? (S)__dmul_rn((double)acc[p], jac[gv]) : (S)acc[p]);
    }
}
extern "C" __global__ void hu_pull_f4(const float* x, float* y, const float* grid, const double* jac,
                                     int jac_on, unsigned c, unsigned ni, unsigned nj, unsigned nk,
                                     unsigned long long n) {
    hu_pull<1>(x, y, grid, jac, jac_on, c, ni, nj, nk, n);
}
extern "C" __global__ void hu_pull_c8(const float* x, float* y, const float* grid, const double* jac,
                                     int jac_on, unsigned c, unsigned ni, unsigned nj, unsigned nk,
                                     unsigned long long n) {
    hu_pull<2>(x, y, grid, jac, jac_on, c, ni, nj, nk, n);
}
extern "C" __global__ void hu_pull_f8(const double* x, double* y, const float* grid, const double* jac,
                                     int jac_on, unsigned c, unsigned ni, unsigned nj, unsigned nk,
                                     unsigned long long n) {
    hu_pull<1>(x, y, grid, jac, jac_on, c, ni, nj, nk, n);
}
extern "C" __global__ void hu_pull_c16(const double* x, double* y, const float* grid, const double* jac,
                                     int jac_on, unsigned c, unsigned ni, unsigned nj, unsigned nk,
                                     unsigned long long n) {
    hu_pull<2>(x, y, grid, jac, jac_on, c, ni, nj, nk, n);
}
