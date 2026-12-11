
// ---- Per-segment reductions (transforms/cuda/reduce.rs) in the host's fixed orders ----
// rd_leaf + rd_fold are kernels/math/reduce.rs's float64 tree: 4096-element leaves at fixed
// offsets, 8 interleaved lanes per leaf combined ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)), the leaf
// sums combined pairwise level by level. Addition commutes exactly, so the xor shuffles give the
// host's lane combination bitwise.
#define RD_LEAF 4096

// Value-order keys (kernels/select order: -NaN first, +NaN last) and back.
__device__ __forceinline__ u32 rd_key(float v) {
    u32 b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float rd_unkey(u32 k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// One thread per (segment, leaf, lane); `center` (per segment, or null) is subtracted first and
// `square` squares the deviation, as leaf_sum does.
extern "C" __global__ void rd_leaf(const float* x, u64 per, u32 nleaf, u32 nseg,
                                   const double* center, u32 square, double* leaves) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)nseg * nleaf * 8;
    double acc = 0.0;
    u64 lf = g / 8;
    u32 lane = (u32)(g % 8);
    if (g < total) {
        u64 seg = lf / nleaf, leaf = lf % nleaf;
        const float* s = x + seg * per;
        double c = center ? center[seg] : 0.0;
        u64 end = min(per, (leaf + 1) * (u64)RD_LEAF);
        for (u64 i = leaf * RD_LEAF + lane; i < end; i += 8) {
            double d = __dsub_rn((double)s[i], c);
            acc = __dadd_rn(acc, square ? __dmul_rn(d, d) : d);
        }
    }
    acc = __dadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    acc = __dadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __dadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    if (g < total && lane == 0) leaves[lf] = acc;
}

// One block per segment: the leaf sums combined pairwise, level by level, ping-ponging between
// `a` (the leaves) and `b`; the segment's sum lands in out[seg].
extern "C" __global__ void rd_fold(double* a, double* b, u32 nleaf, double* out) {
    u64 seg = blockIdx.x;
    double* p = a + seg * nleaf;
    double* q = b + seg * nleaf;
    u32 len = nleaf;
    while (len > 1) {
        u32 half = (len + 1) / 2;
        for (u32 i = threadIdx.x; i < half; i += blockDim.x)
            q[i] = 2 * i + 1 < len ? __dadd_rn(p[2 * i], p[2 * i + 1]) : p[2 * i];
        __syncthreads();
        double* t = p; p = q; q = t;
        len = half;
    }
    if (threadIdx.x == 0) out[seg] = p[0];
}

// min / max of each segment as kernels/select::min_max_by_threads: the first occurrence wins a
// tie (so a -0 / +0 tie keeps the earlier one), and a NaN anywhere gives the first NaN for both.
// Partials per (block, segment): lo, hi, nan indices (u64, all-ones for none).
#define RD_NONE 0xffffffffffffffffull
__device__ __forceinline__ void rd_take(const float* s, u64* lo, u64* hi, u64* nan, u64 i) {
    if (i == RD_NONE) return;
    float v = s[i];
    if (isnan(v)) { if (i < *nan) *nan = i; return; }
    if (*lo == RD_NONE) { *lo = i; *hi = i; return; }
    float l = s[*lo], h = s[*hi];
    if (v < l || (v == l && i < *lo)) *lo = i;
    if (v > h || (v == h && i < *hi)) *hi = i;
}
__device__ void rd_mm_block(const float* s, u64* lo, u64* hi, u64* nan) {
    __shared__ u64 sl[256], sh[256], sn[256];
    sl[threadIdx.x] = *lo; sh[threadIdx.x] = *hi; sn[threadIdx.x] = *nan;
    __syncthreads();
    for (u32 k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) {
            u64 l = sl[threadIdx.x], h = sh[threadIdx.x], n = sn[threadIdx.x];
            u64 o = threadIdx.x + k;
            rd_take(s, &l, &h, &n, sl[o]);
            rd_take(s, &l, &h, &n, sh[o]);
            if (sn[o] < n) n = sn[o];
            sl[threadIdx.x] = l; sh[threadIdx.x] = h; sn[threadIdx.x] = n;
        }
        __syncthreads();
    }
    *lo = sl[0]; *hi = sh[0]; *nan = sn[0];
}
// grid (parts, nseg): partials at part[3 (seg parts + block) + {0,1,2}].
extern "C" __global__ void rd_mm_part(const float* x, u64 per, u64* part) {
    const float* s = x + (u64)blockIdx.y * per;
    u64 lo = RD_NONE, hi = RD_NONE, nan = RD_NONE;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < per;
         i += (u64)gridDim.x * blockDim.x)
        rd_take(s, &lo, &hi, &nan, i);
    rd_mm_block(s, &lo, &hi, &nan);
    if (threadIdx.x == 0) {
        u64* p = part + 3 * ((u64)blockIdx.y * gridDim.x + blockIdx.x);
        p[0] = lo; p[1] = hi; p[2] = nan;
    }
}
// One block per segment folds its `parts` partials: mm[2 seg] = lo, mm[2 seg + 1] = hi (the first
// NaN for both when there is one).
extern "C" __global__ void rd_mm_fold(const float* x, u64 per, const u64* part, u32 parts,
                                      float* mm) {
    const float* s = x + (u64)blockIdx.x * per;
    u64 lo = RD_NONE, hi = RD_NONE, nan = RD_NONE;
    for (u32 k = threadIdx.x; k < parts; k += blockDim.x) {
        const u64* p = part + 3 * ((u64)blockIdx.x * parts + k);
        rd_take(s, &lo, &hi, &nan, p[0]);
        rd_take(s, &lo, &hi, &nan, p[1]);
        if (p[2] < nan) nan = p[2];
    }
    rd_mm_block(s, &lo, &hi, &nan);
    if (threadIdx.x == 0) {
        float l = nan != RD_NONE ? s[nan] : s[lo], h = nan != RD_NONE ? s[nan] : s[hi];
        mm[2 * blockIdx.x] = l;
        mm[2 * blockIdx.x + 1] = h;
    }
}

// Value-order keys of every `step`-th element of each segment (`m` keys per segment); nan[seg]
// (zeroed by the caller) is set when a selected element is NaN.
extern "C" __global__ void rd_keys(const float* x, u64 per, u64 step, u64 m, u32 nseg,
                                   u32* keys, u32* nan) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m * nseg) return;
    u64 seg = g / m, i = g % m;
    float v = x[seg * per + i * step];
    keys[g] = rd_key(v);
    if (isnan(v)) atomicOr(nan + seg, 1u);
}
// The two order statistics the selection state holds, per segment: stats[2 s], stats[2 s + 1].
extern "C" __global__ void rd_stats(const u32* state, u32 nseg, float* stats) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    stats[2 * s] = rd_unkey(state[5 * s]);
    stats[2 * s + 1] = rd_unkey(state[5 * s + 2]);
}
