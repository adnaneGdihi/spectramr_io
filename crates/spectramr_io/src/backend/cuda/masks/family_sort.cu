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

// ---- ascending bitonic sort of planes of `pad` (a power of two) (key, value) pairs, launched by
// masks/sort.rs. Values are distinct within a plane, so the order is total: equal keys go by value,
// as the host's stable sort. ----
#define SORT_CHUNK 2048  // sort.rs CHUNK

// The lower index of pair `p` of a step whose partners lie `j` apart.
template <typename I> __device__ __forceinline__ I pair_low(I p, u32 j) {
    I low = (I)(j - 1);
    return ((p & ~low) << 1) | (p & low);
}

// Order the pair at (i, x): ascending when `up`.
__device__ __forceinline__ void order_pair(u64* k, u32* v, u64 i, u64 x, bool up) {
    u64 ki = k[i], kx = k[x];
    u32 vi = v[i], vx = v[x];
    if ((kx < ki || (kx == ki && vx < vi)) == up) {
        k[i] = kx; k[x] = ki;
        v[i] = vx; v[x] = vi;
    }
}

// Block b works in shared memory on chunk b of the planes: every stage up to the chunk's length
// (`stage` 0), or the steps of `stage` whose partners lie inside a chunk.
extern "C" __global__ void fm_sort(u64* keys, u32* vals, u32 pad, u32 stage) {
    __shared__ u64 k[SORT_CHUNK];
    __shared__ u32 v[SORT_CHUNK];
    u32 n = min(pad, (u32)SORT_CHUNK), t = threadIdx.x, nt = blockDim.x;
    u64 at = (u64)blockIdx.x * n;
    u32 base = (u32)at & (pad - 1);
    for (u32 i = t; i < n; i += nt) { k[i] = keys[at + i]; v[i] = vals[at + i]; }
    __syncthreads();
    for (u32 size = stage ? stage : 2; size <= (stage ? stage : n); size <<= 1) {
        for (u32 j = min(size, n) >> 1; j > 0; j >>= 1) {
            for (u32 p = t; p < n / 2; p += nt) {
                u32 i = pair_low(p, j);
                order_pair(k, v, i, i + j, ((base + i) & size) == 0);
            }
            __syncthreads();
        }
    }
    for (u32 i = t; i < n; i += nt) { keys[at + i] = k[i]; vals[at + i] = v[i]; }
}

// One step of `stage` whose partners lie `j` >= SORT_CHUNK apart, a thread per pair of all planes.
extern "C" __global__ void fm_sort_step(u64* keys, u32* vals, u32 pad, u32 stage, u32 j, u64 pairs) {
    u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    u64 i = pair_low(p, j);
    order_pair(keys, vals, i, i + j, ((u32)i & (pad - 1) & stage) == 0);
}
