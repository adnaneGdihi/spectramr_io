// The per-pixel coil ops on torch's stream: coils/combine.rs::unit_coil_rss_threads and
// kernels/linalg/mix.rs::mix_native, one thread per output column or element, no atomics. The
// module compiles without FMA contraction, so every sum is the host's, in the host's order.

typedef unsigned long long ULL;

#define UCR_GROUP 16u
#define GRID_LOOP(o, total) \
    for (ULL o = blockIdx.x * (ULL)blockDim.x + threadIdx.x; o < (total); \
         o += (ULL)gridDim.x * blockDim.x)

// |v| of one map element: the real magnitude, or the correctly rounded hypot (reduce.rs).
__device__ __forceinline__ float ucr_mag(const float* m, ULL e, unsigned cplx) {
    return cplx ? hypot_cr(m[2 * e], m[2 * e + 1]) : fabsf(m[e]);
}
__device__ __forceinline__ double ucr_mag(const double* m, ULL e, unsigned cplx) {
    return cplx ? hypot64_cr(m[2 * e], m[2 * e + 1]) : fabs(m[e]);
}
__device__ __forceinline__ float ucr_sqrt(float v) { return sqrtf(v); }
__device__ __forceinline__ double ucr_sqrt(double v) { return sqrt(v); }

// One thread per (p, q) column of (pre, C, post) maps: sqrt(sum_c |m|^2 + eps) in torch's coil
// groups of 16, then m / root (a real map) or m * (1 / root) (a complex map), NaN canonical.
template <typename R>
__device__ void ucr(const R* m, R* out, unsigned cplx, ULL pre, unsigned c, ULL post, R eps) {
    GRID_LOOP(o, pre * post) {
        ULL p = o / post, q = o % post;
        R acc = 0;
        for (unsigned g = 0; g < c; g += UCR_GROUP) {
            R part = 0;
            unsigned end = min(g + UCR_GROUP, c);
            for (unsigned ch = g; ch < end; ++ch) {
                R v = ucr_mag(m, (p * c + ch) * post + q, cplx);
                part = part + v * v;
            }
            acc = g == 0 ? part : acc + part;
        }
        R root = ucr_sqrt(acc + eps);
        R r = (R)1 / root;
        for (unsigned ch = 0; ch < c; ++ch) {
            ULL e = (p * c + ch) * post + q;
            if (cplx) {
                out[2 * e] = rt_canon(m[2 * e] * r);
                out[2 * e + 1] = rt_canon(m[2 * e + 1] * r);
            } else {
                out[e] = rt_canon(m[e] / root);
            }
        }
    }
}

extern "C" __global__ void ucr_f4(const float* m, float* out, unsigned cplx,
                                  unsigned long long pre, unsigned c, unsigned long long post,
                                  float eps) {
    ucr<float>(m, out, cplx, pre, c, post, eps);
}
extern "C" __global__ void ucr_f8(const double* m, double* out, unsigned cplx,
                                  unsigned long long pre, unsigned c, unsigned long long post,
                                  double eps) {
    ucr<double>(m, out, cplx, pre, c, post, eps);
}

// y[p, k, q] = sum_c M[(p,) k, c] x[p, c, q], coils in order from 0 as mix.rs's register block
// sums them. Complex data are interleaved (re, im) elements; `pairs` data hold coil c as the real
// planes 2c (re) and 2c + 1 (im). M is complex of the data's precision.
template <typename R>
__device__ void cmx(const R* m, const R* x, R* y, unsigned per_slice, unsigned pairs, ULL pre,
                    unsigned c, unsigned k, ULL post) {
    GRID_LOOP(o, pre * k * post) {
        ULL q = o % post, r = o / post;
        unsigned kk = (unsigned)(r % k);
        ULL p = r / k;
        const R* row = m + 2 * (((per_slice ? p : 0ull) * k + kk) * c);
        R re = 0, im = 0;
        for (unsigned ch = 0; ch < c; ++ch) {
            R zr = row[2 * ch], zi = row[2 * ch + 1], xr, xi;
            if (pairs) {
                ULL pr = (p * c + ch) * 2 * post + q;
                xr = x[pr];
                xi = x[pr + post];
            } else {
                ULL e = (p * c + ch) * post + q;
                xr = x[2 * e];
                xi = x[2 * e + 1];
            }
            re = re + (zr * xr - zi * xi);
            im = im + (zr * xi + zi * xr);
        }
        if (pairs) {
            ULL pr = (p * k + kk) * 2 * post + q;
            y[pr] = rt_canon(re);
            y[pr + post] = rt_canon(im);
        } else {
            ULL e = (p * k + kk) * post + q;
            y[2 * e] = rt_canon(re);
            y[2 * e + 1] = rt_canon(im);
        }
    }
}

extern "C" __global__ void cmx_f4(const float* m, const float* x, float* y, unsigned per_slice,
                                  unsigned pairs, unsigned long long pre, unsigned c, unsigned k,
                                  unsigned long long post) {
    cmx<float>(m, x, y, per_slice, pairs, pre, c, k, post);
}
extern "C" __global__ void cmx_f8(const double* m, const double* x, double* y, unsigned per_slice,
                                  unsigned pairs, unsigned long long pre, unsigned c, unsigned k,
                                  unsigned long long post) {
    cmx<double>(m, x, y, per_slice, pairs, pre, c, k, post);
}
