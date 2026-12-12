// ForegroundMaskExtractor (transforms/project/foreground.rs): per item, the first channel's |x|
// in float32 as the host lifts it, torch's 0.99 quantile of its positive values by an exact
// radix selection (runtime/select.cu, ranks from the device count), clamped below at 1e-6, and
// the label map |x| > float32(threshold) * upper in the source dtype. Keys of the positive
// magnitudes are their bits (value order); every other lane sorts last.
__device__ __forceinline__ float fg_h2f(unsigned short h) {
    unsigned s = (unsigned)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        float f = __fmul_rn((float)m, 5.9604644775390625e-8f);  // m 2^-24, exact
        return s ? -f : f;
    }
    if (e == 31) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
__device__ __forceinline__ float fg_mag(float v) { return fabsf(v); }
__device__ __forceinline__ float fg_mag(double v) { return __double2float_rn(fabs(v)); }
__device__ __forceinline__ float fg_mag(unsigned char v) { return (float)v; }
__device__ __forceinline__ float fg_mag(unsigned short v) { return (float)v; }
__device__ __forceinline__ float fg_mag(short v) {
    return (float)(short)(v < 0 ? (unsigned short)(0u - (unsigned)v) : (unsigned short)v);
}
__device__ __forceinline__ float fg_mag(int v) {
    return __int2float_rn(v < 0 ? (int)(0u - (unsigned)v) : v);
}
__device__ __forceinline__ float fg_mag(float2 z) { return hypot_cr(z.x, z.y); }
__device__ __forceinline__ float fg_mag(double2 z) {
    return __double2float_rn(hypot64_cr(z.x, z.y));
}
struct FgHalf { unsigned short h; };
__device__ __forceinline__ float fg_mag(FgHalf v) { return fabsf(fg_h2f(v.h)); }

__device__ __forceinline__ void fg_put(float* o, bool k) { *o = k ? 1.0f : 0.0f; }
__device__ __forceinline__ void fg_put(double* o, bool k) { *o = k ? 1.0 : 0.0; }
__device__ __forceinline__ void fg_put(unsigned char* o, bool k) { *o = k; }
__device__ __forceinline__ void fg_put(unsigned short* o, bool k) { *o = k; }
__device__ __forceinline__ void fg_put(short* o, bool k) { *o = k; }
__device__ __forceinline__ void fg_put(int* o, bool k) { *o = k; }
__device__ __forceinline__ void fg_put(float2* o, bool k) { *o = make_float2(k ? 1.0f : 0.0f, 0.0f); }
__device__ __forceinline__ void fg_put(double2* o, bool k) { *o = make_double2(k ? 1.0 : 0.0, 0.0); }
__device__ __forceinline__ void fg_put(FgHalf* o, bool k) { o->h = k ? 0x3C00 : 0; }

// grid (blocks over n, items): keys of item k's first channel (n lanes, items `stride` apart)
// and the count of its positive magnitudes (count zeroed by the caller).
template <typename T>
__device__ void fg_keys(const T* x, unsigned long long n, unsigned long long stride,
                        unsigned* keys, unsigned* count) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned k = blockIdx.y;
    bool in = false;
    if (i < n) {
        float m = fg_mag(x[k * stride + i]);
        in = m > 0.0f;
        keys[k * n + i] = in ? __float_as_uint(m) : 0xFFFFFFFFu;
    }
    unsigned c = __popc(__ballot_sync(0xffffffffu, in));
    if ((threadIdx.x & 31) == 0 && c) atomicAdd(count + k, c);
}

// The cut of each item: lerp_torch of the two order statistics, clamped below at 1e-6, times
// the float32 threshold; +inf when the item has no positive value (every lane is then 0).
extern "C" __global__ void fg_cut(const unsigned* state, const float* weight,
                                  const unsigned* count, unsigned b, float threshold, float* cut) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    if (count[s] == 0) { cut[s] = RT_INF_F; return; }
    const unsigned* st = state + 5 * s;
    float lo = __uint_as_float(st[0]), hi = __uint_as_float(st[2]), w = weight[s];
    float d = __fsub_rn(hi, lo);
    float q = fabsf(w) < 0.5f ? __fmaf_rn(w, d, lo) : __fmaf_rn(__fsub_rn(w, 1.f), d, hi);
    float upper = q < 1e-6f ? 1e-6f : q;
    cut[s] = __fmul_rn(threshold, upper);
}

// grid (blocks over n, items): out (B, 1, ...) = |x| > cut in the mask dtype O.
template <typename T, typename O>
__device__ void fg_mask(const T* x, O* out, unsigned long long n, unsigned long long stride,
                        const float* cut) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned k = blockIdx.y;
    if (i >= n) return;
    fg_put(out + k * n + i, fg_mag(x[k * stride + i]) > cut[k]);
}

#define FG_OPS(tag, T, O)                                                                       \
    extern "C" __global__ void fg_keys_##tag(const T* x, unsigned long long n,                  \
                                             unsigned long long stride, unsigned* keys,         \
                                             unsigned* count) {                                 \
        fg_keys<T>(x, n, stride, keys, count);                                                  \
    }                                                                                           \
    extern "C" __global__ void fg_mask_##tag(const T* x, O* out, unsigned long long n,          \
                                             unsigned long long stride, const float* cut) {     \
        fg_mask<T, O>(x, out, n, stride, cut);                                                  \
    }
FG_OPS(f4, float, float)
FG_OPS(f8, double, double)
FG_OPS(c8, float2, float2)
FG_OPS(c16, double2, double2)
FG_OPS(u1, unsigned char, unsigned char)
FG_OPS(u2, unsigned short, int)  // the host lift widens a uint16 mask to int32
FG_OPS(i2, short, short)
FG_OPS(i4, int, int)
FG_OPS(f2, FgHalf, FgHalf)
