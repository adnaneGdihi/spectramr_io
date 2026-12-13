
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
// `square` squares the deviation, as leaf_sum does. `count` (per segment, or null for `per`)
// ends a segment early: the host's tree over its first count values, since an empty leaf adds
// +0.0 and no leaf sum is -0.0.
extern "C" __global__ void rd_leaf(const float* x, u64 per, const u32* count, u32 nleaf, u32 nseg,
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
        u64 n = count ? (u64)count[seg] : per;
        u64 end = min(n, (leaf + 1) * (u64)RD_LEAF), i = leaf * RD_LEAF + lane;
        // Loads issued 16 ahead of the (ordered) additions, so each thread keeps 16 in flight.
        for (; i + 15 * 8 < end; i += 16 * 8) {
            float v[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) v[k] = __ldg(s + i + 8 * k);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                double d = __dsub_rn((double)v[k], c);
                acc = __dadd_rn(acc, square ? __dmul_rn(d, d) : d);
            }
        }
        for (; i < end; i += 8) {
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
// Min/max state carried in registers: values beside their indices, so the scan reads each
// element once (re-reading s[lo] per element thrashes L2 once many blocks are resident).
struct RdMM { float lv, hv; u64 li, hi, ni; };
__device__ __forceinline__ void rd_take(RdMM* m, float v, u64 i) {
    if (i == RD_NONE) return;
    if (isnan(v)) { if (i < m->ni) m->ni = i; return; }
    if (m->li == RD_NONE) { m->li = m->hi = i; m->lv = m->hv = v; return; }
    if (v < m->lv || (v == m->lv && i < m->li)) { m->lv = v; m->li = i; }
    if (v > m->hv || (v == m->hv && i < m->hi)) { m->hv = v; m->hi = i; }
}
__device__ void rd_mm_block(RdMM* m) {
    __shared__ u64 sl[256], sh[256], sn[256];
    __shared__ float vl[256], vh[256];
    u32 t = threadIdx.x;
    sl[t] = m->li; sh[t] = m->hi; sn[t] = m->ni; vl[t] = m->lv; vh[t] = m->hv;
    __syncthreads();
    for (u32 k = blockDim.x / 2; k > 0; k >>= 1) {
        if (t < k) {
            RdMM a = {vl[t], vh[t], sl[t], sh[t], sn[t]};
            u32 o = t + k;
            rd_take(&a, vl[o], sl[o]);
            rd_take(&a, vh[o], sh[o]);
            if (sn[o] < a.ni) a.ni = sn[o];
            sl[t] = a.li; sh[t] = a.hi; sn[t] = a.ni; vl[t] = a.lv; vh[t] = a.hv;
        }
        __syncthreads();
    }
    m->li = sl[0]; m->hi = sh[0]; m->ni = sn[0]; m->lv = vl[0]; m->hv = vh[0];
}
// grid (parts, nseg): partials at part[3 (seg parts + block) + {0,1,2}].
extern "C" __global__ void rd_mm_part(const float* x, u64 per, u64* part) {
    const float* s = x + (u64)blockIdx.y * per;
    RdMM m = {0.f, 0.f, RD_NONE, RD_NONE, RD_NONE};
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < per;
         i += (u64)gridDim.x * blockDim.x)
        rd_take(&m, s[i], i);
    rd_mm_block(&m);
    if (threadIdx.x == 0) {
        u64* p = part + 3 * ((u64)blockIdx.y * gridDim.x + blockIdx.x);
        p[0] = m.li; p[1] = m.hi; p[2] = m.ni;
    }
}
// One block per segment folds its `parts` partials: mm[2 seg] = lo, mm[2 seg + 1] = hi (the first
// NaN for both when there is one).
extern "C" __global__ void rd_mm_fold(const float* x, u64 per, const u64* part, u32 parts,
                                      float* mm) {
    const float* s = x + (u64)blockIdx.x * per;
    RdMM m = {0.f, 0.f, RD_NONE, RD_NONE, RD_NONE};
    for (u32 k = threadIdx.x; k < parts; k += blockDim.x) {
        const u64* p = part + 3 * ((u64)blockIdx.x * parts + k);
        if (p[0] != RD_NONE) rd_take(&m, s[p[0]], p[0]);
        if (p[1] != RD_NONE) rd_take(&m, s[p[1]], p[1]);
        if (p[2] < m.ni) m.ni = p[2];
    }
    rd_mm_block(&m);
    if (threadIdx.x == 0) {
        u64 nan = m.ni;
        float l = nan != RD_NONE ? s[nan] : m.lv, h = nan != RD_NONE ? s[nan] : m.hv;
        mm[2 * blockIdx.x] = l;
        mm[2 * blockIdx.x + 1] = h;
    }
}

// Value-order keys of every `step`-th element of each segment (`m` keys per segment); nan[seg]
// (zeroed by the caller) is set when a selected element is NaN. With `count` (per segment, or
// null), only the first count[seg] keys are written, and rd_hist reads only those.
extern "C" __global__ void rd_keys(const float* x, u64 per, u64 step, u64 m, u32 nseg,
                                   const u32* count, u32* keys, u32* nan) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m * nseg) return;
    u64 seg = g / m, i = g % m;
    if (count && i >= count[seg]) return;
    float v = x[seg * per + i * step];
    keys[g] = rd_key(v);
    if (isnan(v)) atomicOr(nan + seg, 1u);
}

// q_init at each segment's own ranks: numpy's _get_indexes for percentile p of count[seg]
// values (quantile.rs index_numpy), the lerp weight in t[seg]; an empty segment takes rank 0.
extern "C" __global__ void rd_rank_init(u32* state, u32* hist, u32 nseg, const u32* count,
                                        double p, double* t) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 512 * nseg) hist[i] = 0;
    if (i >= nseg) return;
    u32 n = count[i], r0 = 0, r1 = 0;
    double w = 0.0;
    if (n > 0) {
        double last = (double)(n - 1), virt = __dmul_rn(last, __ddiv_rn(p, 100.0));
        if (virt >= last) { r0 = r1 = n - 1; w = __dadd_rn(virt, 1.0); }
        else if (virt < 0.0) { w = virt; }
        else { double f = floor(virt); r0 = (u32)f; r1 = r0 + 1; w = __dsub_rn(virt, f); }
    }
    u32* st = state + 5 * i;
    st[0] = 0; st[1] = r0; st[2] = 0; st[3] = r1; st[4] = 0;
    t[i] = w;
}
// The two order statistics the selection state holds, per segment: stats[2 s], stats[2 s + 1].
extern "C" __global__ void rd_stats(const u32* state, u32 nseg, float* stats) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    stats[2 * s] = rd_unkey(state[5 * s]);
    stats[2 * s + 1] = rd_unkey(state[5 * s + 2]);
}

// q_hist (runtime/select.cu) with one shared histogram pair per warp: intensity keys share a few
// top bytes, so a block-wide histogram serialises its atomics on one or two bins. Same counts,
// same state flag; blockDim.x must be 256. With `count` (or null), segment s reads its first
// count[s] keys only: the ranks lie below the count, so the keys above it never move a pick.
extern "C" __global__ void rd_hist(const unsigned* keys, unsigned per, unsigned shift,
                                   unsigned* state, unsigned* hist, const unsigned* count) {
    __shared__ unsigned h[8][512];
    for (unsigned t = threadIdx.x; t < 8 * 512; t += blockDim.x) (&h[0][0])[t] = 0;
    __syncthreads();
    unsigned s = blockIdx.y, w = threadIdx.x >> 5;
    const unsigned* k = keys + (unsigned long long)s * per;
    unsigned p0 = state[5 * s], p1 = state[5 * s + 2];
    unsigned n = count ? min(count[s], per) : per;
    bool nan = false;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned key = k[i];
        if (shift == 24) {
            nan |= key > 0x7f800000u;
            atomicAdd(&h[w][key >> 24], 1u);
        } else {
            unsigned hb = shift + 8, d = (key >> shift) & 255u;
            if ((key >> hb) == (p0 >> hb)) atomicAdd(&h[w][d], 1u);
            if ((key >> hb) == (p1 >> hb)) atomicAdd(&h[w][256 + d], 1u);
        }
    }
    if (nan) atomicOr(state + 5 * s + 4, 1u);
    __syncthreads();
    for (unsigned t = threadIdx.x; t < 512; t += blockDim.x) {
        unsigned b = shift == 24 ? (t & 255u) : t, c = 0;
        for (int q = 0; q < 8; ++q) c += h[q][b];
        if (c) atomicAdd(hist + 512 * s + t, c);
    }
}

// Each segment's smallest and largest value-order key (atomicMin/Max on u32: exact and
// order-free); kmm (2 per segment) must hold (~0, 0). The radix select's rank 0 and n - 1.
// stats[2 s] = stats[2 s + 1] = the smallest (hi = 0) or largest (hi = 1) value of segment s.
extern "C" __global__ void rd_kpick(const u32* kmm, u32 nseg, u32 hi, float* stats) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    float v = rd_unkey(kmm[2 * s + hi]);
    stats[2 * s] = v;
    stats[2 * s + 1] = v;
}

// rd_mm_part and the exact key min/max in one read (kmm initialised by rd_kinit): RescaleIntensity's extreme
// percentiles need the exact key min/max beside the first-NaN min/max of the same item.
extern "C" __global__ void rd_kinit(u32* kmm, u32 nseg) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < nseg) { kmm[2 * s] = 0xffffffffu; kmm[2 * s + 1] = 0; }
}
__device__ __forceinline__ void rd_kfold(u32 lo, u32 hi, u32* kmm) {
    for (int o = 16; o > 0; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    if ((threadIdx.x & 31) == 0) { atomicMin(kmm, lo); atomicMax(kmm + 1, hi); }
}
extern "C" __global__ void rd_mm_kpart(const float* x, u64 per, u64* part, u32* kmm) {
    const float* s = x + (u64)blockIdx.y * per;
    RdMM m = {0.f, 0.f, RD_NONE, RD_NONE, RD_NONE};
    u32 lo = 0xffffffffu, hi = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < per;
         i += (u64)gridDim.x * blockDim.x) {
        float v = s[i];
        rd_take(&m, v, i);
        u32 k = rd_key(v);
        lo = min(lo, k);
        hi = max(hi, k);
    }
    rd_kfold(lo, hi, kmm + 2 * blockIdx.y);
    rd_mm_block(&m);
    if (threadIdx.x == 0) {
        u64* p = part + 3 * ((u64)blockIdx.y * gridDim.x + blockIdx.x);
        p[0] = m.li; p[1] = m.hi; p[2] = m.ni;
    }
}
// in_clip and rd_mm_part of its output in one pass (grid (parts, nseg), fold with rd_mm_fold).
extern "C" __global__ void rd_clip_part(const float* x, float* out, const double* cut, u64 per,
                                        u64* part) {
    u64 s = blockIdx.y, base = s * per;
    double lo = cut[2 * s], hi = cut[2 * s + 1];
    bool bad = isnan(lo) || isnan(hi);
    float fill = (float)lo + (float)hi;
    RdMM m = {0.f, 0.f, RD_NONE, RD_NONE, RD_NONE};
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < per;
         i += (u64)gridDim.x * blockDim.x) {
        double f = (double)x[base + i];
        float v = bad ? fill : (float)(isnan(f) ? f : fmin(fmax(f, lo), hi));
        out[base + i] = v;
        rd_take(&m, v, i);
    }
    rd_mm_block(&m);
    if (threadIdx.x == 0) {
        u64* p = part + 3 * (s * gridDim.x + blockIdx.x);
        p[0] = m.li; p[1] = m.hi; p[2] = m.ni;
    }
}

// q_pick (runtime/select.cu) with one warp per (segment, rank) instead of one serial thread: the
// first digit d < 255 whose inclusive prefix count passes the rank (else 255), the rank made
// relative to it, and the histogram row cleared. Integer prefix sums: the same digit and rank.
extern "C" __global__ void rd_pick(unsigned* hist, unsigned* state, unsigned b, unsigned shift) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x, wid = g >> 5, lane = g & 31u;
    if (wid >= 2 * b) return;
    unsigned s = wid / 2, r = wid % 2;
    unsigned* h = hist + 512 * s + 256 * r;
    unsigned* st = state + 5 * s + 2 * r;
    unsigned rank = st[1], v[8], own = 0;
    for (int q = 0; q < 8; ++q) { v[q] = h[8 * lane + q]; own += v[q]; }
    unsigned incl = own;
    for (int o = 1; o < 32; o <<= 1) {
        unsigned t = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= (unsigned)o) incl += t;
    }
    unsigned excl = incl - own;
    // The lane holding the pick: the first whose inclusive count passes the rank (lane 31 else).
    unsigned hit = __ballot_sync(0xffffffffu, rank < incl);
    unsigned at = hit ? __ffs(hit) - 1 : 31u;
    if (lane == at) {
        unsigned cum = excl, d = 8 * lane;
        for (int q = 0; q < 8 && d < 255; ++q, ++d) {
            if (rank < cum + v[q]) break;
            cum += v[q];
        }
        st[0] |= d << shift;
        st[1] = rank - cum;
    }
    __syncwarp();
    for (int q = 0; q < 8; ++q) h[8 * lane + q] = 0;
}
