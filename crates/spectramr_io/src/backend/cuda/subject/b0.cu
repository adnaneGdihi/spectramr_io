// B0FromEcho (transforms/device/b0.rs): one thread per (item, pixel); the coil sum of
// e1 conj(e0) in float32 in channel order (num_complex's product and sum, each op rounded on its
// own), the angle as float64 atan2 rounded once, divided by 2 pi delta_te in float32.
template <typename O> __device__ __forceinline__ O b0_out(float v);
template <> __device__ __forceinline__ float b0_out<float>(float v) { return v; }
template <> __device__ __forceinline__ double b0_out<double>(float v) { return (double)v; }
template <> __device__ __forceinline__ unsigned short b0_out<unsigned short>(float v) { return lf_f2h(v); }

template <typename O>
__device__ void b0_map(const float2* x, O* out, const int* ce, unsigned n, unsigned long long hw,
                       float div, unsigned items) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= hw * items) return;
    unsigned b = (unsigned)(e / hw);
    unsigned long long p = e % hw;
    unsigned coils = (unsigned)ce[2 * b], echoes = (unsigned)ce[2 * b + 1];
    const float2* z = x + (unsigned long long)b * n * hw;
    float re = 0.0f, im = 0.0f;
    for (unsigned c = 0; c < coils; ++c) {
        float2 a = z[(unsigned long long)(c * echoes + 1) * hw + p];
        float2 q = z[(unsigned long long)(c * echoes) * hw + p];
        float qi = -q.y;
        float tr = __fsub_rn(__fmul_rn(a.x, q.x), __fmul_rn(a.y, qi));
        float ti = __fadd_rn(__fmul_rn(a.x, qi), __fmul_rn(a.y, q.x));
        re = __fadd_rn(re, tr);
        im = __fadd_rn(im, ti);
    }
    float ang = __double2float_rn(atan2((double)im, (double)re));
    out[e] = b0_out<O>(rt_canon(__fdiv_rn(ang, div)));
}

#define B0(TAG, O)                                                                               \
    extern "C" __global__ void b0_map_##TAG(const float2* x, O* out, const int* ce, unsigned n,  \
                                            unsigned long long hw, float div, unsigned items) {  \
        b0_map<O>(x, out, ce, n, hw, div, items);                                                \
    }
B0(f, float)
B0(d, double)
B0(h, unsigned short)
