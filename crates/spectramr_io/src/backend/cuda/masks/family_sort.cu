// Block-wide helpers of the mask kernels: one block per plane, every loop strided over blockDim.x
// (at most 1024), every barrier reached by all threads. No sort or scan leaves the block.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned char u8;
typedef long long i64;
__device__ __forceinline__ i64 imax(i64 a, i64 b) { return a > b ? a : b; }
__device__ __forceinline__ i64 imin(i64 a, i64 b) { return a < b ? a : b; }
#define MAXKEY 0xFFFFFFFFFFFFFFFFull

// Order-preserving maps of an IEEE value onto an unsigned key: Rust's `total_cmp`.
__device__ __forceinline__ u64 tkey32(float x) {
    u32 b = __float_as_uint(x);
    return (u64)((b & 0x80000000u) ? ~b : (b | 0x80000000u));
}
__device__ __forceinline__ u64 tkey64(double x) {
    u64 b = (u64)__double_as_longlong(x);
    return (b >> 63) ? ~b : (b | 0x8000000000000000ull);
}

// Ascending bitonic sort of `n` (a power of two) (key, value) pairs in global memory by one block.
// Values are distinct, so the order is total: equal keys go by value, as the host's stable sort.
__device__ void block_bitonic(u64* k, u32* v, u32 n) {
    for (u32 size = 2; size <= n; size <<= 1) {
        for (u32 j = size >> 1; j > 0; j >>= 1) {
            for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
                u32 x = i ^ j;
                if (x > i) {
                    bool up = (i & size) == 0;
                    bool gt = k[x] < k[i] || (k[x] == k[i] && v[x] < v[i]);
                    if (gt == up) {
                        u64 tk = k[i]; k[i] = k[x]; k[x] = tk;
                        u32 tv = v[i]; v[i] = v[x]; v[x] = tv;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// The sum of `v` over the block, to every thread.
__device__ u32 block_sum(u32 v) {
    __shared__ u32 acc;
    if (threadIdx.x == 0) acc = 0;
    __syncthreads();
    atomicAdd(&acc, v);
    __syncthreads();
    u32 r = acc;
    __syncthreads();
    return r;
}

// out = exclusive prefix sums of a[0..n); returns the total to every thread.
__device__ u32 block_exscan(const u32* a, u32* out, u32 n) {
    __shared__ u32 sh[1024];
    u32 t = threadIdx.x, nt = blockDim.x;
    u32 chunk = (n + nt - 1) / nt, lo = min(t * chunk, n), hi = min(lo + chunk, n);
    u32 s = 0;
    for (u32 i = lo; i < hi; ++i) s += a[i];
    sh[t] = s;
    __syncthreads();
    for (u32 off = 1; off < nt; off <<= 1) {
        u32 add = t >= off ? sh[t - off] : 0;
        __syncthreads();
        sh[t] += add;
        __syncthreads();
    }
    u32 run = sh[t] - s, total = sh[nt - 1];
    for (u32 i = lo; i < hi; ++i) { out[i] = run; run += a[i]; }
    __syncthreads();
    return total;
}

// Block b of the grid sorts plane b: `pad` pairs at keys + b * pad.
extern "C" __global__ void fm_sort(u64* keys, u32* vals, u32 pad) {
    block_bitonic(keys + (u64)blockIdx.x * pad, vals + (u64)blockIdx.x * pad, pad);
}
