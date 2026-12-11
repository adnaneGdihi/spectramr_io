// AcquiredNoisePower: per (item, key) the share of (H, W) pixels whose coil sum of |k| (in coil
// order, in the held precision) is > 0, times C, rounded to float32. One block per item; the
// count is an integer, so the block reduction is exact.
__device__ __forceinline__ float np_abs(float2 v) { return hypot_cr(v.x, v.y); }
__device__ __forceinline__ double np_abs(double2 v) { return hypot64_cr(v.x, v.y); }
template <typename T, typename R>
__device__ void np_power(const T* x, float* out, unsigned c, unsigned long long plane,
                         unsigned k, unsigned col) {
    __shared__ unsigned long long part[256];
    unsigned item = blockIdx.x;
    const T* s = x + (unsigned long long)item * c * plane;
    unsigned long long hit = 0;
    for (unsigned long long p = threadIdx.x; p < plane; p += blockDim.x) {
        R acc = 0;
        for (unsigned ch = 0; ch < c; ++ch) {
            T v = s[(unsigned long long)ch * plane + p];
            acc = acc + np_abs(v);
        }
        hit += acc > (R)0;
    }
    part[threadIdx.x] = hit;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float acquired = __fdiv_rn((float)part[0], (float)plane);
        out[(unsigned long long)item * k + col] = __double2float_rn((double)acquired * (double)c);
    }
}
extern "C" __global__ void np_power_c8(const float2* x, float* out, unsigned c,
                                       unsigned long long plane, unsigned k, unsigned col) {
    np_power<float2, float>(x, out, c, plane, k, col);
}
extern "C" __global__ void np_power_c16(const double2* x, float* out, unsigned c,
                                        unsigned long long plane, unsigned k, unsigned col) {
    np_power<double2, double>(x, out, c, plane, k, col);
}
