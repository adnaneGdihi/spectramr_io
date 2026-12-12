// RepetitionRegister's device estimate (kernels::repetition::register::group_shifts), one pair
// p = (item b, load position i >= 1) against position 0. Every float64 op is rounded on its own.
// rr_cross: the window's cross-power sum_s ref conj(mov) in float64, kept for the refinement and
// rounded to complex64 at its ifftshift position; rr_surface: after the inverse cuFFT, the
// fftshifted modulus summed over coils in float32; rr_argmax: torch.argmax (first max, a NaN
// wins); rr_dft / rr_tmp / rr_fine: the 75 x 75 matrix-DFT refinement; rr_table: each item's
// ramp shifts (ay - dy_i, ax - dx_i), NaN at the anchor.
#define RR_R 75
#define RR_HALF 37

__device__ __forceinline__ double rr_grid(unsigned k) {
    return __ddiv_rn((double)k - (double)RR_HALF, 50.0);
}

template <typename T>
__device__ void rr_cross(const T* src, double* cp, float* z, unsigned n, unsigned long long item,
                         unsigned s_src, unsigned lo, unsigned sw, unsigned c, unsigned h,
                         unsigned w, unsigned long long total) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    unsigned long long hw = (unsigned long long)h * w, plane = c * hw;
    unsigned x = (unsigned)(e % w), y = (unsigned)(e / w % h), cc = (unsigned)(e / hw % c);
    unsigned long long p = e / plane;
    unsigned b = (unsigned)(p / (n - 1)), i = (unsigned)(p % (n - 1)) + 1;
    unsigned long long off = (unsigned long long)cc * hw + (unsigned long long)y * w + x;
    const T* r = src + 2 * ((unsigned long long)b * item + (unsigned long long)lo * plane + off);
    const T* m = src + 2 * ((unsigned long long)b * item +
                            ((unsigned long long)i * s_src + lo) * plane + off);
    double re = 0.0, im = 0.0;
    for (unsigned s = 0; s < sw; ++s) {
        double ar = (double)r[2 * s * plane], ai = (double)r[2 * s * plane + 1];
        double br = (double)m[2 * s * plane], bi = (double)m[2 * s * plane + 1];
        re = __dadd_rn(re, __dadd_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi)));
        im = __dadd_rn(im, __dsub_rn(__dmul_rn(ai, br), __dmul_rn(ar, bi)));
    }
    cp[2 * e] = re;
    cp[2 * e + 1] = im;
    unsigned zy = (y + h - h / 2) % h, zx = (x + w - w / 2) % w;
    unsigned long long q = p * plane + (unsigned long long)cc * hw + (unsigned long long)zy * w + zx;
    z[2 * q] = __double2float_rn(re);
    z[2 * q + 1] = __double2float_rn(im);
}

extern "C" __global__ void rr_cross_f(const float* src, double* cp, float* z, unsigned n,
                                      unsigned long long item, unsigned s_src, unsigned lo,
                                      unsigned sw, unsigned c, unsigned h, unsigned w,
                                      unsigned long long total) {
    rr_cross<float>(src, cp, z, n, item, s_src, lo, sw, c, h, w, total);
}
extern "C" __global__ void rr_cross_d(const double* src, double* cp, float* z, unsigned n,
                                      unsigned long long item, unsigned s_src, unsigned lo,
                                      unsigned sw, unsigned c, unsigned h, unsigned w,
                                      unsigned long long total) {
    rr_cross<double>(src, cp, z, n, item, s_src, lo, sw, c, h, w, total);
}

extern "C" __global__ void rr_surface(const float* z, float* surf, unsigned c, unsigned h,
                                      unsigned w, float scale, unsigned long long total) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    unsigned long long hw = (unsigned long long)h * w;
    unsigned x = (unsigned)(e % w), y = (unsigned)(e / w % h);
    unsigned long long p = e / hw;
    unsigned sy = (y + h - h / 2) % h, sx = (x + w - w / 2) % w;
    float acc = 0.0f;
    for (unsigned cc = 0; cc < c; ++cc) {
        const float* v = z + 2 * ((p * c + cc) * hw + (unsigned long long)sy * w + sx);
        acc = __fadd_rn(acc, hypot_cr(__fmul_rn(v[0], scale), __fmul_rn(v[1], scale)));
    }
    surf[e] = acc;
}

// Block p: the first index of the maximum of v[p * len ..], a NaN winning at its first index.
template <typename T>
__device__ void rr_argmax(const T* v, unsigned long long len, long long* idx) {
    __shared__ T sv[256];
    __shared__ long long si[256];
    const T* a = v + (unsigned long long)blockIdx.x * len;
    T best = (T)0;
    long long bi = -1;
    for (unsigned long long k = threadIdx.x; k < len; k += blockDim.x) {
        T x = a[k];
        bool nan = x != x, bnan = best != best;
        if (bi < 0 || (nan && !bnan) || (!bnan && !nan && x > best)) {
            best = x;
            bi = (long long)k;
        }
    }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            T x = sv[threadIdx.x + s], y = sv[threadIdx.x];
            long long xi = si[threadIdx.x + s], yi = si[threadIdx.x];
            bool take;
            if (xi < 0) take = false;
            else if (yi < 0) take = true;
            else if (x != x || y != y) take = (x != x) && (y == y || xi < yi);
            else take = x > y || (x == y && xi < yi);
            if (take) {
                sv[threadIdx.x] = x;
                si[threadIdx.x] = xi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) idx[blockIdx.x] = si[0];
}
extern "C" __global__ void rr_argmax_f(const float* v, unsigned long long len, long long* idx) {
    rr_argmax<float>(v, len, idx);
}
extern "C" __global__ void rr_argmax_d(const double* v, unsigned long long len, long long* idx) {
    rr_argmax<double>(v, len, idx);
}

// ey (pair, R, h) and ex (pair, R, w): exp(2 pi i (coarse + grid_r) f_j).
extern "C" __global__ void rr_dft(const long long* idx, double* ey, double* ex, unsigned h,
                                  unsigned w, unsigned long long total) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    unsigned hw = h + w;
    unsigned j = (unsigned)(e % hw), r = (unsigned)(e / hw % RR_R);
    unsigned long long p = e / ((unsigned long long)hw * RR_R);
    long long k = idx[p];
    bool rows = j < h;
    unsigned n = rows ? h : w, jj = rows ? j : j - h;
    double coarse = rows ? (double)(k / w) - (double)(h / 2) : (double)(k % w) - (double)(w / 2);
    double f = __ddiv_rn((double)jj - (double)(n / 2), (double)n);
    double phi = __dmul_rn(__dmul_rn(6.283185307179586, __dadd_rn(coarse, rr_grid(r))), f);
    double* o = rows ? ey + 2 * ((p * RR_R + r) * h + jj) : ex + 2 * ((p * RR_R + r) * w + jj);
    o[0] = cos(phi);
    o[1] = sin(phi);
}

// tmp (pair, c, R, w) = sum_y ey[r][y] cp[c][y][x].
extern "C" __global__ void rr_tmp(const double* cp, const double* ey, double* tmp, unsigned c,
                                  unsigned h, unsigned w, unsigned long long total) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    unsigned x = (unsigned)(e % w), r = (unsigned)(e / w % RR_R), cc = (unsigned)(e / w / RR_R % c);
    unsigned long long p = e / ((unsigned long long)w * RR_R * c);
    const double* a = ey + 2 * (p * RR_R + r) * h;
    const double* b = cp + 2 * ((p * c + cc) * h * w + x);
    double re = 0.0, im = 0.0;
    for (unsigned y = 0; y < h; ++y) {
        double ar = a[2 * y], ai = a[2 * y + 1];
        double br = b[2 * (unsigned long long)y * w], bi = b[2 * (unsigned long long)y * w + 1];
        re = __dadd_rn(re, __dsub_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi)));
        im = __dadd_rn(im, __dadd_rn(__dmul_rn(ar, bi), __dmul_rn(ai, br)));
    }
    tmp[2 * e] = re;
    tmp[2 * e + 1] = im;
}

// fine (pair, R_y, R_x) = sum_c |sum_x ex[s][x] tmp[c][r][x]|.
extern "C" __global__ void rr_fine(const double* tmp, const double* ex, double* fine, unsigned c,
                                   unsigned w, unsigned long long total) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    unsigned s = (unsigned)(e % RR_R), r = (unsigned)(e / RR_R % RR_R);
    unsigned long long p = e / (RR_R * RR_R);
    const double* a = ex + 2 * (p * RR_R + s) * w;
    double acc = 0.0;
    for (unsigned cc = 0; cc < c; ++cc) {
        const double* b = tmp + 2 * (((p * c + cc) * RR_R + r) * w);
        double re = 0.0, im = 0.0;
        for (unsigned x = 0; x < w; ++x) {
            double ar = a[2 * x], ai = a[2 * x + 1], br = b[2 * x], bi = b[2 * x + 1];
            re = __dadd_rn(re, __dsub_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi)));
            im = __dadd_rn(im, __dadd_rn(__dmul_rn(ar, bi), __dmul_rn(ai, br)));
        }
        acc = __dadd_rn(acc, hypot64_cr(re, im));
    }
    fine[e] = acc;
}

__device__ void rr_shift(const long long* idx, const long long* idx2, unsigned b, unsigned i,
                         unsigned n, unsigned h, unsigned w, double* dy, double* dx) {
    if (i == 0) {
        *dy = 0.0;
        *dx = 0.0;
        return;
    }
    unsigned long long p = (unsigned long long)b * (n - 1) + i - 1;
    long long k = idx[p], f = idx2[p];
    double cy = (double)(k / w) - (double)(h / 2), cx = (double)(k % w) - (double)(w / 2);
    *dy = -__dadd_rn(cy, rr_grid((unsigned)(f / RR_R)));
    *dx = -__dadd_rn(cx, rr_grid((unsigned)(f % RR_R)));
}

extern "C" __global__ void rr_table(const long long* idx, const long long* idx2,
                                    const double* anchors, double* table, unsigned n, unsigned h,
                                    unsigned w, unsigned items) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= items * n) return;
    unsigned b = e / n, i = e % n, a = (unsigned)anchors[b];
    double* o = table + 2 * (unsigned long long)e;
    if (i == a) {
        o[0] = o[1] = __longlong_as_double(0x7ff8000000000000LL);
        return;
    }
    double ay, ax, dy, dx;
    rr_shift(idx, idx2, b, a, n, h, w, &ay, &ax);
    rr_shift(idx, idx2, b, i, n, h, w, &dy, &dx);
    o[0] = __dsub_rn(ay, dy);
    o[1] = __dsub_rn(ax, dx);
}
