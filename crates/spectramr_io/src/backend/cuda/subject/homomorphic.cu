// The homomorphic bias-field stages (transforms/device/homomorphic.rs), every step in float64 as
// the host's, with r() the float32 rounding of a float32 image. hb_corr is the host's
// correlate1d (kernels/conv/mod.rs::correlate): zero outside, its tap order per symmetry.
__device__ __forceinline__ double hb_r(double v, int f32) {
    return f32 ? (double)__double2float_rn(v) : v;
}

extern "C" __global__ void hb_mag_f4(const float* x, double* m, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) m[e] = (double)fabsf(x[e]);
}
extern "C" __global__ void hb_mag_f8(const double* x, double* m, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) m[e] = fabs(x[e]);
}
extern "C" __global__ void hb_mag_c8(const float2* x, double* m, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) m[e] = (double)hypot_cr(x[e].x, x[e].y);
}
extern "C" __global__ void hb_mag_c16(const double2* x, double* m, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) m[e] = hypot64_cr(x[e].x, x[e].y);
}

// ln and exp against the host's glibc: a float32 image takes runtime/powpos.cu's float64 ln/exp
// (a few float64 ulp, so the float32 rounding is the correctly rounded one but within ~1e-15 of
// a midpoint); a float64 image's normal argument takes runtime/rng.cu's fdlibm log (< 1 ulp);
// anything else, and a float64 exp, CUDA's within-an-ulp log/exp.
__device__ __forceinline__ double hb_ln(double a, int f32) {
    if (f32 && a > 0.0 && a < __int_as_float(0x7f800000)) return pp_ln_f32((float)a);
    if (!f32 && a >= 2.2250738585072014e-308 && a < __int_as_float(0x7f800000)) return fd_log(a);
    return log(a);
}
__device__ __forceinline__ double hb_exp(double y, int f32) {
    if (f32 && fabs(y) < 700.0) return pp_exp_f64(y);
    return exp(y);
}

extern "C" __global__ void hb_log(const double* m, double* l, double eps, int f32,
                                  unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) l[e] = hb_r(hb_ln(hb_r(__dadd_rn(m[e], hb_r(eps, f32)), f32), f32), f32);
}

// One output per thread over (planes, W, H, D); `axis` 1 runs along W, 2 along H.
extern "C" __global__ void hb_corr(const double* src, double* dst, const double* w, unsigned k,
                                   unsigned s1, int sym, unsigned nw, unsigned nh, unsigned nd,
                                   unsigned axis, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long stride = axis == 1 ? (unsigned long long)nh * nd : nd;
    unsigned len = axis == 1 ? nw : nh;
    unsigned i = (unsigned)(axis == 1 ? e / stride % nw : e / nd % nh);
    const double* line = src + (e - (unsigned long long)i * stride);
#define HB_AT(j) ((j) < 0 || (j) >= (long long)len ? 0.0 : line[(unsigned long long)(j) * stride])
    long long c = i;
    unsigned s2 = k - s1 - 1;
    double acc;
    if (sym != 0) {
        acc = __dmul_rn(HB_AT(c), w[s1]);
        for (unsigned j = s1; j >= 1; --j) {
            double lo = HB_AT(c - (long long)j), hi = HB_AT(c + (long long)j);
            double t = sym > 0 ? __dadd_rn(lo, hi) : __dsub_rn(lo, hi);
            acc = __dadd_rn(acc, __dmul_rn(t, w[s1 - j]));
        }
    } else {
        acc = __dmul_rn(HB_AT(c + (long long)s2), w[s1 + s2]);
        for (unsigned q = 0; q < s1 + s2; ++q)
            acc = __dadd_rn(acc, __dmul_rn(HB_AT(c - (long long)s1 + q), w[q]));
    }
#undef HB_AT
    dst[e] = acc;
}

__device__ __forceinline__ void hb_store(void* out, unsigned long long e, double v, int f32) {
    if (f32) ((float*)out)[e] = __double2float_rn(v);
    else ((double*)out)[e] = v;
}

// Decomposition: bias = r(G*log), anatomy = r(log - bias).
extern "C" __global__ void hb_dec_out(const double* l, const double* g, void* bias, void* anat,
                                      int f32, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    double b = hb_r(g[e], f32);
    if (bias) hb_store(bias, e, b, f32);
    hb_store(anat, e, __dsub_rn(l[e], b), f32);
}

// Per plane: max |v| with a NaN winning (one block per plane).
extern "C" __global__ void hb_peak(const double* m, double* peak, unsigned long long per) {
    __shared__ double sv[256];
    const double* a = m + (unsigned long long)blockIdx.x * per;
    double v = -__int_as_float(0x7f800000);
    for (unsigned long long q = threadIdx.x; q < per; q += blockDim.x) {
        double x = a[q];
        if (v != v) break;
        if (x != x || x > v) v = x;
    }
    sv[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            double p = sv[threadIdx.x], q = sv[threadIdx.x + s];
            sv[threadIdx.x] = (p != p) ? p : ((q != q || q > p) ? q : p);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) peak[blockIdx.x] = sv[0];
}

extern "C" __global__ void hb_fg(const double* m, const double* peak, double* fg, double* num,
                                 double frac, int f32, unsigned long long per,
                                 unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    double thr = hb_r(__dmul_rn(frac, peak[e / per]), f32);
    double v = m[e];
    double f = v > thr ? 1.0 : 0.0;
    fg[e] = f;
    num[e] = hb_r(__dmul_rn(f, hb_r(hb_ln(fmax(v, 1e-12), f32 && (float)fmax(v, 1e-12) == fmax(v, 1e-12)), f32)), f32);
}

extern "C" __global__ void hb_ratio(const double* a, const double* d, double* b, int f32,
                                    unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) b[e] = hb_r(__ddiv_rn(hb_r(a[e], f32), fmax(hb_r(d[e], f32), 1e-6)), f32);
}

// Per plane: r(r(sum b f) / max(sum f, 1)), a fixed-order tree (one block per plane).
extern "C" __global__ void hb_centre(const double* b, const double* fg, double* centre, int f32,
                                     unsigned long long per) {
    __shared__ double st[256], sc[256];
    unsigned long long o = (unsigned long long)blockIdx.x * per;
    double t = 0.0, c = 0.0;
    for (unsigned long long q = threadIdx.x; q < per; q += blockDim.x) {
        t = __dadd_rn(t, __dmul_rn(b[o + q], fg[o + q]));
        c = __dadd_rn(c, fg[o + q]);
    }
    st[threadIdx.x] = t;
    sc[threadIdx.x] = c;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            st[threadIdx.x] = __dadd_rn(st[threadIdx.x], st[threadIdx.x + s]);
            sc[threadIdx.x] = __dadd_rn(sc[threadIdx.x], sc[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) centre[blockIdx.x] = hb_r(__ddiv_rn(hb_r(st[0], f32), fmax(sc[0], 1.0)), f32);
}

// Correction: b = r(r(b - centre) f), y = r(x r(exp(-b))).
extern "C" __global__ void hb_cor_out(const void* x, const double* b, const double* centre,
                                      const double* fg, void* y, void* bias, int f32,
                                      unsigned long long per, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    double v = hb_r(__dmul_rn(hb_r(__dsub_rn(b[e], centre[e / per]), f32), fg[e]), f32);
    if (y) {
        double xv = f32 ? (double)((const float*)x)[e] : ((const double*)x)[e];
        hb_store(y, e, __dmul_rn(xv, hb_r(hb_exp(-v, f32), f32)), f32);
    }
    hb_store(bias, e, v, f32);
}
