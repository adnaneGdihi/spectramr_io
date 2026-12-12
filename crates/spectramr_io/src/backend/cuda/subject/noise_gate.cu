// NoiseGateTransform: per item, the rank-r |x| by an exact 8-bit radix select on its order key
// (NaN above every number, both zeros equal), then x gated by |x| > floor. Integer images gate
// their float32 lift. state per item: [prefix, rank] (u64); hist 256 u32 per item.
__device__ __forceinline__ unsigned long long ng_key(float a) {
    return isnan(a) ? 0xffffffffull : (unsigned long long)__float_as_uint(fabsf(a));
}
__device__ __forceinline__ unsigned long long ng_key(double a) {
    return isnan(a) ? 0xffffffffffffffffull : (unsigned long long)__double_as_longlong(fabs(a));
}
__device__ __forceinline__ float ng_lift(float v) { return v; }
__device__ __forceinline__ double ng_lift(double v) { return v; }
template <typename T> __device__ __forceinline__ float ng_lift(T v) { return (float)v; }

extern "C" __global__ void ng_init(unsigned long long* state, unsigned* hist, unsigned b,
                                   unsigned long long rank) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b * 256) hist[i] = 0;
    if (i < b) { state[2 * i] = 0; state[2 * i + 1] = rank; }
}
// grid (blocks, b): counts of the keys agreeing with the prefix above `shift + 8`.
template <typename T>
__device__ void ng_hist(const T* x, unsigned long long per, unsigned shift, unsigned bits,
                        const unsigned long long* state, unsigned* hist) {
    __shared__ unsigned h[256];
    for (unsigned k = threadIdx.x; k < 256; k += blockDim.x) h[k] = 0;
    __syncthreads();
    unsigned item = blockIdx.y;
    unsigned long long hi = shift + 8 >= bits ? 0ull : ~0ull << (shift + 8), pre = state[2 * item];
    const T* s = x + (unsigned long long)item * per;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < per;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long k = ng_key(ng_lift(s[i]));
        if ((k & hi) == (pre & hi)) atomicAdd(h + ((k >> shift) & 255u), 1u);
    }
    __syncthreads();
    for (unsigned k = threadIdx.x; k < 256; k += blockDim.x)
        if (h[k]) atomicAdd(hist + item * 256 + k, h[k]);
}
extern "C" __global__ void ng_pick(unsigned long long* state, unsigned* hist, unsigned b,
                                   unsigned shift) {
    unsigned item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= b) return;
    unsigned* h = hist + item * 256;
    unsigned long long r = state[2 * item + 1], cum = 0;
    unsigned bin = 255;
    for (unsigned k = 0; k < 256; ++k) {
        if (cum + h[k] > r) { bin = k; break; }
        cum += h[k];
    }
    state[2 * item] |= (unsigned long long)bin << shift;
    state[2 * item + 1] = r - cum;
    for (unsigned k = 0; k < 256; ++k) h[k] = 0;
}
template <typename T, typename O>
__device__ void ng_gate(const T* x, O* out, unsigned long long per, unsigned long long total,
                        const unsigned long long* state, double value) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    O v = ng_lift(x[i]);
    unsigned long long floor = state[2 * (i / per)];
    bool keep = !isnan(v) && ng_key(v) > floor;
    if (value == 0.0) out[i] = rt_canon(v * (keep ? (O)1 : (O)0));
    else out[i] = rt_canon(keep ? v : (O)value);
}
#define NG(TAG, T, O)                                                                            \
    extern "C" __global__ void ng_hist_##TAG(const T* x, unsigned long long per, unsigned shift,  \
                                             unsigned bits, const unsigned long long* state,      \
                                             unsigned* hist) {                                    \
        ng_hist<T>(x, per, shift, bits, state, hist);                                            \
    }                                                                                            \
    extern "C" __global__ void ng_gate_##TAG(const T* x, O* out, unsigned long long per,          \
                                             unsigned long long total,                            \
                                             const unsigned long long* state, double value) {     \
        ng_gate<T, O>(x, out, per, total, state, value);                                         \
    }
NG(f4, float, float)
NG(f8, double, double)
NG(u1, unsigned char, float)
NG(i1, signed char, float)
NG(i2, short, float)
NG(u2, unsigned short, float)
NG(i4, int, float)
NG(u4, unsigned int, float)
NG(i8, long long, float)
NG(u8, unsigned long long, float)
