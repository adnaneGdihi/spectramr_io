// AcquiredNoisePower: per (item, key) the share of (H, W) pixels whose coil sum of |k| (in coil
// order, in the held precision) is > 0, times C, rounded to float32. Blocks of NP_SPAN pixels
// count their hits (block_fold) and add them to the item's integer counter, so the total is exact
// in any order; np_finish divides.
#define NP_SPAN 1024
__device__ __forceinline__ float np_abs(float2 v) { return hypot_cr(v.x, v.y); }
__device__ __forceinline__ double np_abs(double2 v) { return hypot64_cr(v.x, v.y); }
template <typename T, typename R>
__device__ void np_count(const T* x, unsigned long long* hits, unsigned c,
                         unsigned long long plane, unsigned k, unsigned col) {
    __shared__ unsigned long long sh[256];
    unsigned item = blockIdx.y;
    const T* s = x + (unsigned long long)item * c * plane;
    unsigned long long p0 = (unsigned long long)blockIdx.x * NP_SPAN, hit = 0;
    unsigned long long p1 = min(p0 + NP_SPAN, plane);
    for (unsigned long long p = p0 + threadIdx.x; p < p1; p += blockDim.x) {
        R acc = 0;
        for (unsigned ch = 0; ch < c; ++ch) acc = acc + np_abs(s[(unsigned long long)ch * plane + p]);
        hit += acc > (R)0;
    }
    unsigned long long n = block_fold(hit, sh, FoldAdd());
    if (threadIdx.x == 0 && n) atomicAdd(hits + (unsigned long long)item * k + col, n);
}
extern "C" __global__ void np_count_c8(const float2* x, unsigned long long* hits, unsigned c,
                                       unsigned long long plane, unsigned k, unsigned col) {
    np_count<float2, float>(x, hits, c, plane, k, col);
}
extern "C" __global__ void np_count_c16(const double2* x, unsigned long long* hits, unsigned c,
                                        unsigned long long plane, unsigned k, unsigned col) {
    np_count<double2, double>(x, hits, c, plane, k, col);
}
extern "C" __global__ void np_zero(unsigned long long* hits, unsigned n) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) hits[t] = 0;
}
// out[item, col] from the counts; `coils` and `planes` per key column.
extern "C" __global__ void np_finish(const unsigned long long* hits, float* out, const unsigned* coils,
                                     const unsigned long long* planes, unsigned b, unsigned k) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= b * k) return;
    unsigned col = t % k;
    float acquired = __fdiv_rn((float)hits[t], (float)planes[col]);
    out[t] = __double2float_rn((double)acquired * (double)coils[col]);
}
