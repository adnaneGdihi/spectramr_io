// SfcConformalFmriKeys (transforms/device/sfc_keys.rs). Every value is the host's float32 or
// float64 arithmetic operation for operation (the intrinsics below never contract), so the keys
// equal the host's bit for bit: no libm call enters. sk_axis is torch.linspace(-1, 1, n) with the
// fused multiply-add of its CPU kernel; the Jacobian axis is that line over sqrt 2 in float64.
#define SK_RSQRT2 __longlong_as_double(0x3FE6A09E667F3BCDll)

__device__ __forceinline__ float sk_fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double sk_fma(double a, double b, double c) { return __fma_rn(a, b, c); }
__device__ __forceinline__ float sk_div(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ double sk_div(double a, double b) { return __ddiv_rn(a, b); }
__device__ __forceinline__ float sk_cv(float*, double v) { return __double2float_rn(v); }
__device__ __forceinline__ double sk_cv(double*, double v) { return v; }

template <typename T>
__device__ T sk_axis(unsigned i, unsigned n) {
    T step = sk_div((T)2, (T)(n - 1));
    return i < n / 2 ? sk_fma(step, (T)i, (T)-1) : sk_fma(-step, (T)(n - i - 1), (T)1);
}

template <typename T>
__device__ double sk_disk(unsigned i, unsigned n) {
    double v = n == 1 ? -1.0 : (double)sk_axis<T>(i, n);
    return __dmul_rn(v, SK_RSQRT2);
}

// |Phi'| at the sample (i, j): 1 / radius, or (1 - |a|^2) / |1 - conj(a) z|^2.
template <typename T>
__device__ double sk_jval(unsigned long long q, unsigned h, unsigned w, unsigned map, double p0,
                          double p1) {
    if (map == 0) return __ddiv_rn(1.0, p0);
    double x = sk_disk<T>((unsigned)(q % w), w), y = sk_disk<T>((unsigned)(q / w), h);
    double p = __dsub_rn(1.0, __dadd_rn(__dmul_rn(p0, x), __dmul_rn(p1, y)));
    double s = __dsub_rn(__dmul_rn(p0, y), __dmul_rn(p1, x));
    double num = __dsub_rn(__dsub_rn(1.0, __dmul_rn(p0, p0)), __dmul_rn(p1, p1));
    return __ddiv_rn(num, __dadd_rn(__dmul_rn(p, p), __dmul_rn(s, s)));
}

template <typename T>
__device__ void sk_jac(T* out, unsigned long long n, unsigned h, unsigned w, unsigned map,
                       double p0, double p1) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    out[e] = sk_cv((T*)0, sk_jval<T>(e % ((unsigned long long)h * w), h, w, map, p0, p1));
}

// One block: the first non-finite sample (row, column) -> status 1; else the smallest J below
// the bound -> status 2 with the minimum in aux; every item gets the same code (J is shared).
template <typename T>
__device__ void sk_status(int* status, double* aux, unsigned items, unsigned h, unsigned w,
                          unsigned map, double p0, double p1, double bound) {
    __shared__ double smin[256];
    __shared__ unsigned long long sbad[256];
    unsigned long long hw = (unsigned long long)h * w, bad = ~0ull;
    double mn = RT_INF_D;
    for (unsigned long long q = threadIdx.x; q < hw; q += blockDim.x) {
        double v = (double)sk_cv((T*)0, sk_jval<T>(q, h, w, map, p0, p1));
        if (v - v != 0.0) {
            if (q < bad) bad = q;
        } else if (v < mn) {
            mn = v;
        }
    }
    smin[threadIdx.x] = mn;
    sbad[threadIdx.x] = bad;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (smin[threadIdx.x + s] < smin[threadIdx.x]) smin[threadIdx.x] = smin[threadIdx.x + s];
            if (sbad[threadIdx.x + s] < sbad[threadIdx.x]) sbad[threadIdx.x] = sbad[threadIdx.x + s];
        }
        __syncthreads();
    }
    bool nan = sbad[0] != ~0ull, low = !nan && smin[0] < bound;
    for (unsigned k = threadIdx.x; k < items; k += blockDim.x) {
        status[k] = nan ? 1 : (low ? 2 : 0);
        aux[2 * k] = nan ? (double)(sbad[0] / w) : smin[0];
        aux[2 * k + 1] = nan ? (double)(sbad[0] % w) : 0.0;
    }
}

// (rows, 64, 64, 2) cells (x_j, y_i); a complex grid writes the value then an exact zero.
template <typename T>
__device__ void sk_grid(T* out, unsigned long long n, unsigned cplx) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    T v = sk_axis<T>((unsigned)((e & 1) == 0 ? (e >> 1) & 63 : (e >> 7) & 63), 64);
    if (cplx) {
        out[2 * e] = v;
        out[2 * e + 1] = (T)0;
    } else {
        out[e] = v;
    }
}

// (rows, t) the stimulus regressor: 1 on every eighth timepoint.
template <typename T>
__device__ void sk_design(T* out, unsigned long long n, unsigned t, unsigned cplx) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    T v = (e % t) % 8 == 0 ? (T)1 : (T)0;
    if (cplx) {
        out[2 * e] = v;
        out[2 * e + 1] = (T)0;
    } else {
        out[e] = v;
    }
}

#define SK(TAG, T)                                                                               \
    extern "C" __global__ void sk_jac_##TAG(T* out, unsigned long long n, unsigned h,            \
                                            unsigned w, unsigned map, double p0, double p1) {    \
        sk_jac<T>(out, n, h, w, map, p0, p1);                                                    \
    }                                                                                            \
    extern "C" __global__ void sk_status_##TAG(int* status, double* aux, unsigned items,         \
                                               unsigned h, unsigned w, unsigned map, double p0,  \
                                               double p1, double bound) {                        \
        sk_status<T>(status, aux, items, h, w, map, p0, p1, bound);                              \
    }                                                                                            \
    extern "C" __global__ void sk_grid_##TAG(T* out, unsigned long long n, unsigned cplx) {      \
        sk_grid<T>(out, n, cplx);                                                                \
    }                                                                                            \
    extern "C" __global__ void sk_design_##TAG(T* out, unsigned long long n, unsigned t,         \
                                               unsigned cplx) {                                  \
        sk_design<T>(out, n, t, cplx);                                                           \
    }
SK(f4, float)
SK(f8, double)
