// The per-pixel coil ops on torch's stream: coils/combine.rs::unit_coil_rss_threads and
// kernels/linalg/mix.rs::mix_native, one thread per output column, element or pixel tile, no
// atomics. The module compiles without FMA contraction, so every sum is the host's, in the host's
// order.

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

// The same sums for many output rows: one thread per pixel and tile of KT rows reads each x
// element once per tile instead of once per row, with every output's sum unchanged (so bitwise
// `cmx`). Its register tile costs more than the re-reads save at few rows; `mod.rs` picks by k.
#define CMX_KT_F4 16u
#define CMX_KT_F8 8u
template <typename R, unsigned KT>
__device__ void cmxt(const R* __restrict__ m, const R* __restrict__ x, R* __restrict__ y,
                     unsigned per_slice, unsigned pairs, ULL pre, unsigned c, unsigned k,
                     ULL post) {
    unsigned tiles = (k + KT - 1) / KT;
    GRID_LOOP(o, pre * tiles * post) {
        ULL q = o % post, r = o / post;
        unsigned k0 = (unsigned)(r % tiles) * KT;
        ULL p = r / tiles;
        unsigned kn = min(KT, k - k0);
        const R* rows = m + 2 * (((per_slice ? p : 0ull) * k + k0) * c);
        R re[KT], im[KT];
#pragma unroll
        for (unsigned j = 0; j < KT; ++j) re[j] = im[j] = 0;
        for (unsigned ch = 0; ch < c; ++ch) {
            R xr, xi;
            if (pairs) {
                ULL pr = (p * c + ch) * 2 * post + q;
                xr = x[pr];
                xi = x[pr + post];
            } else {
                ULL e = (p * c + ch) * post + q;
                xr = x[2 * e];
                xi = x[2 * e + 1];
            }
#pragma unroll
            for (unsigned j = 0; j < KT; ++j) {
                if (j < kn) {
                    R zr = __ldg(rows + 2 * (j * c + ch)), zi = __ldg(rows + 2 * (j * c + ch) + 1);
                    re[j] = re[j] + (zr * xr - zi * xi);
                    im[j] = im[j] + (zr * xi + zi * xr);
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < KT; ++j) {
            if (j < kn) {
                ULL row = p * k + k0 + j;
                if (pairs) {
                    ULL pr = row * 2 * post + q;
                    y[pr] = rt_canon(re[j]);
                    y[pr + post] = rt_canon(im[j]);
                } else {
                    ULL e = row * post + q;
                    y[2 * e] = rt_canon(re[j]);
                    y[2 * e + 1] = rt_canon(im[j]);
                }
            }
        }
    }
}

extern "C" __global__ void cmxt_f4(const float* m, const float* x, float* y, unsigned per_slice,
                                   unsigned pairs, unsigned long long pre, unsigned c, unsigned k,
                                   unsigned long long post) {
    cmxt<float, CMX_KT_F4>(m, x, y, per_slice, pairs, pre, c, k, post);
}
extern "C" __global__ void cmxt_f8(const double* m, const double* x, double* y,
                                   unsigned per_slice, unsigned pairs, unsigned long long pre,
                                   unsigned c, unsigned k, unsigned long long post) {
    cmxt<double, CMX_KT_F8>(m, x, y, per_slice, pairs, pre, c, k, post);
}

// sqrt(sum_c |x|^2) over the coil axis of (pre, C, post) float32 or complex64 data into
// (pre, post): ucr's sum without the eps and the division, NaN canonical.
extern "C" __global__ void rss_f4(const float* x, float* out, unsigned cplx, unsigned long long pre,
                                  unsigned c, unsigned long long post) {
    GRID_LOOP(o, pre * post) {
        ULL p = o / post, q = o % post;
        float acc = 0;
        for (unsigned g = 0; g < c; g += UCR_GROUP) {
            float part = 0;
            for (unsigned ch = g; ch < min(g + UCR_GROUP, c); ++ch) {
                float v = ucr_mag(x, (p * c + ch) * post + q, cplx);
                part = part + v * v;
            }
            acc = g == 0 ? part : acc + part;
        }
        out[o] = rt_canon(sqrtf(acc));
    }
}
