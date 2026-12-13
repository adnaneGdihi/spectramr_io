
// ---- Blur (transforms/cuda/gauss.rs): kernels/conv's separable correlate1d, one axis a pass ----
// NI_Correlate1D's symmetric loop in float64 (acc = t[c] w[s1], then the taps from the outside
// in), numpy-symmetric ("reflect") extension, rounded to float32 after every axis as the host.
__device__ __forceinline__ long long gs_reflect(long long j, long long n) {
    if (j >= 0 && j < n) return j;
    long long p = 2 * n, r = ((j % p) + p) % p;
    return r >= n ? p - 1 - r : r;
}
// w: each item's taps for this axis at woff[item], radius wr[item].
extern "C" __global__ void gs_pass_reflect(const float* src, float* dst, const double* w, const u32* woff,
                                   const u32* wr, u32 axis, u32 c, u32 nx, u32 ny, u32 nz,
                                   u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 vox = (u64)nx * ny * nz, item = i / ((u64)c * vox), v = i % vox;
    u32 n = axis == 0 ? nx : axis == 1 ? ny : nz;
    u64 inner = axis == 0 ? (u64)ny * nz : axis == 1 ? nz : 1;
    long long p = (long long)((v / inner) % n);
    const float* line = src + (i - v) + (v - (u64)p * inner);
    const double* t = w + woff[item];
    long long s1 = wr[item];
    double acc = __dmul_rn((double)line[p * inner], t[s1]);
    for (long long j = s1; j >= 1; --j) {
        double lo = (double)line[gs_reflect(p - j, n) * inner];
        double hi = (double)line[gs_reflect(p + j, n) * inner];
        acc = __dadd_rn(acc, __dmul_rn(__dadd_rn(lo, hi), t[s1 - j]));
    }
    dst[i] = rt_canon((float)acc);
}
