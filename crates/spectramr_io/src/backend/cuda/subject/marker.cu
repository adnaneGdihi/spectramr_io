// SyntheticMarkerTransform (transforms/device/marker.rs). mk_peak_*: one block per item, max |x|
// with a NaN winning, then clamped below at float32's tiny. mk_plane: per (item, pixel) the max
// over dots of exp(-(dy^2 + dx^2) / den) in float32, a NaN kept. mk_out_*: amplitude * peak *
// plane, in float32 (float32 and complex64 inputs) or float64.
__device__ __forceinline__ float mk_abs(float v) { return fabsf(v); }
__device__ __forceinline__ double mk_abs(double v) { return fabs(v); }
__device__ __forceinline__ float mk_abs(float2 v) {
    return __double2float_rn(__dsqrt_rn(__dadd_rn(__dmul_rn((double)v.x, (double)v.x),
                                                   __dmul_rn((double)v.y, (double)v.y))));
}
__device__ __forceinline__ double mk_abs(double2 v) { return hypot(v.x, v.y); }

template <typename X, typename R>
__device__ void mk_peak(const X* x, R* peak, unsigned long long per) {
    __shared__ R sv[256];
    const X* a = x + (unsigned long long)blockIdx.x * per;
    R m = (R)0;
    bool nan = false;
    for (unsigned long long k = threadIdx.x; k < per; k += blockDim.x) {
        R v = mk_abs(a[k]);
        if (v != v) nan = true;
        else if (v > m) m = v;
    }
    sv[threadIdx.x] = nan ? (R)__int_as_float(0x7fc00000) : m;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            R p = sv[threadIdx.x], q = sv[threadIdx.x + s];
            sv[threadIdx.x] = (p != p || q != q) ? (R)__int_as_float(0x7fc00000) : (q > p ? q : p);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        R v = sv[0];
        R tiny = (R)1.17549435082228750797e-38f;
        peak[blockIdx.x] = (v != v || v >= tiny) ? v : tiny;
    }
}

#define MK_PEAK(TAG, X, R)                                                                       \
    extern "C" __global__ void mk_peak_##TAG(const X* x, R* peak, unsigned long long per) {     \
        mk_peak<X, R>(x, peak, per);                                                             \
    }
MK_PEAK(f4, float, float)
MK_PEAK(f8, double, double)
MK_PEAK(c8, float2, float)
MK_PEAK(c16, double2, double)

extern "C" __global__ void mk_plane(const float* u, float* plane, unsigned markers, unsigned h,
                                    unsigned w, float den, unsigned items) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long hw = (unsigned long long)h * w;
    if (e >= hw * items) return;
    unsigned b = (unsigned)(e / hw);
    unsigned long long q = e % hw;
    const float* c = u + 2ull * markers * b;
    float p = -__int_as_float(0x7f800000);
    for (unsigned m = 0; m < markers; ++m) {
        float cy = __fmul_rn(c[2 * m], (float)h), cx = __fmul_rn(c[2 * m + 1], (float)w);
        float dy = __fsub_rn((float)(q / w), cy), dx = __fsub_rn((float)(q % w), cx);
        float arg = __fdiv_rn(-__fadd_rn(__fmul_rn(dy, dy), __fmul_rn(dx, dx)), den);
        float v = __double2float_rn(exp((double)arg));
        if (v > p || v != v) p = v;
    }
    plane[e] = p;
}

extern "C" __global__ void mk_out_f(const float* plane, const float* peak, float* out, float amp,
                                    unsigned long long per, unsigned long long hw, unsigned d,
                                    unsigned items) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= per * items) return;
    unsigned b = (unsigned)(e / per);
    unsigned long long q = e % per;
    float k = __fmul_rn(amp, peak[b]);
    out[e] = __fmul_rn(k, plane[b * hw + (q / d) % hw]);
}
extern "C" __global__ void mk_out_d(const float* plane, const double* peak, double* out,
                                    double amp, unsigned long long per, unsigned long long hw,
                                    unsigned d, unsigned items) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= per * items) return;
    unsigned b = (unsigned)(e / per);
    unsigned long long q = e % per;
    double k = __dmul_rn(amp, peak[b]);
    out[e] = __dmul_rn(k, (double)plane[b * hw + (q / d) % hw]);
}
