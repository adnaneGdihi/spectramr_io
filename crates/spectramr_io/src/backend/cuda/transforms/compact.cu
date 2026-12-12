// ---- Ordered compaction per row (otsu.rs, masked.rs) ----
// Each row of `len` values keeps those a predicate selects, in order, at the front of its row in
// `out`: cp_count counts per CP_CHUNK-value chunk, cp_scan turns the counts into offsets (and
// the row's kept count), cp_scatter writes. A predicate P has keep(row, j, v).
#define CP_CHUNK 2048u

// grid (chunks, rows), blockDim 256. nz (or null): set when a kept value is non-zero.
template <class P>
__device__ void cp_count(const float* x, u64 len, P p, u32 nchunk, u32* counts, u32* nz) {
    __shared__ u32 c;
    if (threadIdx.x == 0) c = 0;
    __syncthreads();
    u64 row = blockIdx.y, base = (u64)blockIdx.x * CP_CHUNK;
    u32 mine = 0, any = 0;
    for (u64 j = base + threadIdx.x; j < len && j < base + CP_CHUNK; j += blockDim.x) {
        float v = x[row * len + j];
        if (p.keep(row, j, v)) { ++mine; any |= v != 0.0f; }
    }
    atomicAdd(&c, mine);
    if (nz && any) atomicOr(nz + row, 1u);
    __syncthreads();
    if (threadIdx.x == 0) counts[row * nchunk + blockIdx.x] = c;
}

// grid (chunks, rows), blockDim 256: 8 consecutive values per thread, a block scan of the
// threads' counts, then the kept values at the chunk's offset.
template <class P>
__device__ void cp_scatter(const float* x, u64 len, P p, const u32* counts, u32 nchunk,
                           float* out) {
    __shared__ u32 scan[256];
    u64 row = blockIdx.y, base = (u64)blockIdx.x * CP_CHUNK + 8 * threadIdx.x;
    u32 mine = 0;
    for (u32 q = 0; q < 8; ++q) {
        u64 j = base + q;
        if (j < len && p.keep(row, j, x[row * len + j])) ++mine;
    }
    scan[threadIdx.x] = mine;
    __syncthreads();
    for (u32 d = 1; d < 256; d <<= 1) {
        u32 v = threadIdx.x >= d ? scan[threadIdx.x - d] : 0;
        __syncthreads();
        scan[threadIdx.x] += v;
        __syncthreads();
    }
    u32 at = counts[row * nchunk + blockIdx.x] + scan[threadIdx.x] - mine;
    for (u32 q = 0; q < 8; ++q) {
        u64 j = base + q;
        if (j < len) {
            float v = x[row * len + j];
            if (p.keep(row, j, v)) out[row * len + at++] = v;
        }
    }
}

// One block (256 threads) per row: the chunk counts become exclusive offsets, 256 at a time with a
// running carry; kept[row] = the row's total. Integer sums: the serial scan's offsets exactly.
extern "C" __global__ void cp_scan(u32* counts, u32 nchunk, u32 rows, u32* kept) {
    __shared__ u32 sh[256];
    __shared__ u32 carry;
    u32 row = blockIdx.x, t = threadIdx.x;
    if (row >= rows) return;
    u32* c = counts + (u64)row * nchunk;
    if (t == 0) carry = 0;
    __syncthreads();
    for (u32 base = 0; base < nchunk; base += 256) {
        u32 k = base + t, v = k < nchunk ? c[k] : 0;
        sh[t] = v;
        __syncthreads();
        for (u32 o = 1; o < 256; o <<= 1) {
            u32 add = t >= o ? sh[t - o] : 0;
            __syncthreads();
            sh[t] += add;
            __syncthreads();
        }
        u32 incl = sh[t], cb = carry;
        if (k < nchunk) c[k] = cb + incl - v;
        __syncthreads();
        if (t == 255) carry = cb + incl;
        __syncthreads();
    }
    if (t == 0) kept[row] = carry;
}

// Masked statistics: item `row` keeps the voxels its mask selects when flag[row], else all.
struct CpMask {
    const unsigned char* m;
    const u32* flag;
    u64 len;
    __device__ bool keep(u64 row, u64 j, float) const { return !flag[row] || m[row * len + j]; }
};
extern "C" __global__ void mk_count(const float* x, u64 len, const unsigned char* m,
                                    const u32* flag, u32 nchunk, u32* counts) {
    cp_count(x, len, CpMask{m, flag, len}, nchunk, counts, (u32*)0);
}
extern "C" __global__ void mk_scatter(const float* x, u64 len, const unsigned char* m,
                                      const u32* flag, const u32* counts, u32 nchunk,
                                      float* out) {
    cp_scatter(x, len, CpMask{m, flag, len}, counts, nchunk, out);
}

// An empty mask (`count`, or null) leaves the item as it is (the host warns and keeps it): skip
// its step row (`sv`, or null). With `st`, each item's RescaleIntensity warning code: -1 for an
// empty mask, else -2 when every item is constant (`all_const`), else 0.
extern "C" __global__ void mk_skip_empty(const u32* count, u32 nseg, float* sv, int* st,
                                         u32 all_const) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    bool empty = count && count[s] == 0;
    if (empty && sv) sv[6 * s + 5] = 1.f;
    if (st) st[s] = empty ? -1 : (all_const ? -2 : 0);
}
