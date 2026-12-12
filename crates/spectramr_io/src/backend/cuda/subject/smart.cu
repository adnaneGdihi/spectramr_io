// SmartGeometricStandardization (transforms/device/smart.rs). sg_gather_*: out (planes, th, tw,
// d) from in (planes, h, w, d) through the two index tables (-1 zero). sg_bil_*: the host's
// bilinear (kernels/interp/bilinear.rs::plane), FMA placed as its, on each real component.
template <typename E>
__device__ void sg_gather(const E* x, E* y, const int* my, const int* mx, unsigned h, unsigned w,
                          unsigned d, unsigned th, unsigned tw, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned dd = (unsigned)(e % d);
    unsigned j = (unsigned)(e / d % tw), i = (unsigned)(e / d / tw % th);
    unsigned long long p = e / d / tw / th;
    int a = my[i], b = mx[j];
    if (a < 0 || b < 0) {
        y[e] = E{};
        return;
    }
    y[e] = x[((p * h + (unsigned)a) * w + (unsigned)b) * d + dd];
}
struct sg_b16 { double a, b; };
#define SG_G(TAG, E)                                                                             \
    extern "C" __global__ void sg_gather_##TAG(const E* x, E* y, const int* my, const int* mx,  \
                                               unsigned h, unsigned w, unsigned d, unsigned th,  \
                                               unsigned tw, unsigned long long n) {              \
        sg_gather<E>(x, y, my, mx, h, w, d, th, tw, n);                                          \
    }
SG_G(1, unsigned char)
SG_G(2, unsigned short)
SG_G(4, unsigned int)
SG_G(8, unsigned long long)
SG_G(16, sg_b16)

__device__ __forceinline__ float sg_fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double sg_fma(double a, double b, double c) { return __fma_rn(a, b, c); }
__device__ __forceinline__ float sg_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double sg_mul(double a, double b) { return __dmul_rn(a, b); }

// `comps` real components per element (1 real, 2 complex), interleaved as the input's.
template <typename T>
__device__ void sg_bil(const T* x, T* y, const int* t, unsigned h, unsigned w, unsigned d,
                       unsigned th, unsigned tw, unsigned small, unsigned comps,
                       unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned q = (unsigned)(e % comps);
    unsigned long long el = e / comps;
    unsigned dd = (unsigned)(el % d);
    unsigned j = (unsigned)(el / d % tw), i = (unsigned)(el / d / tw % th);
    unsigned long long p = el / d / tw / th;
    const int *y0 = t, *y1 = t + th, *x0 = t + 2 * th, *x1 = x0 + tw;
    unsigned off = (2 * th + 2 * tw) * 4;
    off = (off + 7) / 8 * 8;
    const double* l = (const double*)((const char*)t + off);
    T a0 = (T)l[i], a1 = (T)l[th + i], b0 = (T)l[2 * th + j], b1 = (T)l[2 * th + tw + j];
#define SG_AT(r, c) x[(((p * h + (unsigned)(r)) * w + (unsigned)(c)) * d + dd) * comps + q]
    T v00 = SG_AT(y0[i], x0[j]), v01 = SG_AT(y0[i], x1[j]);
    T v10 = SG_AT(y1[i], x0[j]), v11 = SG_AT(y1[i], x1[j]);
#undef SG_AT
    T out;
    if (small) {
        T acc = sg_fma(v00, sg_mul(a0, b0), sg_mul(v01, sg_mul(a0, b1)));
        out = sg_fma(v11, sg_mul(a1, b1), sg_fma(v10, sg_mul(a1, b0), acc));
    } else {
        T t0 = sg_fma(v00, b0, sg_mul(v01, b1));
        T t1 = sg_fma(v10, b0, sg_mul(v11, b1));
        out = sg_fma(t0, a0, sg_mul(t1, a1));
    }
    y[e] = rt_canon(out);
}
#define SG_B(TAG, T)                                                                             \
    extern "C" __global__ void sg_bil_##TAG(const T* x, T* y, const int* t, unsigned h,         \
                                            unsigned w, unsigned d, unsigned th, unsigned tw,    \
                                            unsigned small, unsigned comps,                      \
                                            unsigned long long n) {                              \
        sg_bil<T>(x, y, t, h, w, d, th, tw, small, comps, n);                                    \
    }
SG_B(f, float)
SG_B(d, double)
