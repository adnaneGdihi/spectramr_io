// The probe of `exec_tests.rs`: what the kernels assume of a warp, one row of words per thread.
#define WORDS 16u
extern "C" __global__ void probe_warp(unsigned* o) {
    unsigned t = threadIdx.x, *r = o + WORDS * (blockIdx.x * blockDim.x + t), a = 0xffffffffu;
    double d = 1000.0 + t;
    r[0] = (unsigned)(int)warpSize;
    r[1] = lane_id();
    r[2] = __activemask();
    r[3] = __ballot_sync(a, t % 3u == 0u);
    r[4] = (unsigned)__any_sync(0xfu << (t & 28u), t % 32u == 5u);
    r[5] = (unsigned)__all_sync(a, t < 32u);
    r[6] = (unsigned)__shfl_sync(a, d, 3);
    r[7] = (unsigned)__shfl_down_sync(a, d, 1);
    r[8] = (unsigned)__shfl_up_sync(a, d, 1);
    unsigned sum = t;
    for (int b = 16; b; b >>= 1) sum += __shfl_xor_sync(a, sum, b);
    r[9] = sum;
    r[10] = (unsigned)__shfl_down_sync(0xfu << (t & 28u), d, 1, 4);
}
// Every thread on one address: the warp-combined path, then a scattered one.
extern "C" __global__ void probe_atomics(unsigned* o) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    warp_max(o, i + 7u);
    warp_min(o + 1, i + 7u);
    warp_or(o + 2, 1u << (i % 30u));
    warp_count(o + 3, i % 3u == 0u);
    warp_count(o + 4 + i % 5u, i % 2u == 0u);
}
// A lane's write to shared memory, a warp barrier, and its neighbour's read.
extern "C" __global__ void probe_barrier(unsigned* o) {
    __shared__ unsigned s[128];
    unsigned t = threadIdx.x, n = (t & ~31u) | ((t + 1u) & 31u), v = t;
    for (int k = 0; k < 16; ++k) {
        s[t] = v * 3u + 1u;
        __syncwarp();
        v = s[n] + (unsigned)k;
        __syncwarp();
    }
    o[blockIdx.x * blockDim.x + t] = v;
}
extern "C" __global__ void probe_hypot(const double* a, const double* b, double* o, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = hypot64_cr(a[i], b[i]);
}
