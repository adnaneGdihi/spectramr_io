// ---- Affine's Otsu border default (transforms/cuda/otsu.rs, transforms/pad_value.rs `otsu`) ----
// Per row (item, channel) of pd_borders' values: the NaN-ignoring min / max, ITK's 128-bin
// histogram with the host's float64 edges, the first strict maximum of the between-class
// variance, then numpy's pairwise mean of the values below the threshold (kept in order) when
// one of them is non-zero. A row the host refuses gets a code (1 non-finite, 2 empty histogram).
#define OT_BINS 128
#define OT_CHUNK 2048u

__device__ __forceinline__ void ot_frame(const float* mm, u64 row, double* lo, double* upper,
                                         double* interval) {
    double l = (double)mm[2 * row], h = (double)mm[2 * row + 1];
    *lo = l;
    *upper = __dadd_rn(h, __ddiv_rn(__ddiv_rn(__dsub_rn(h, l), 128.0), 100.0));
    *interval = __ddiv_rn((double)__double2float_rn(__dsub_rn(*upper, l)), 128.0);
}
__device__ __forceinline__ double ot_edge(double lo, double interval, u32 j) {
    return __dadd_rn(lo, __dmul_rn((double)(float)j, interval));
}

// grid (rows): mm[2 row], mm[2 row + 1] = min, max of the row ignoring NaN (+inf, -inf when
// every value is NaN). blockDim.x must be 256.
extern "C" __global__ void ot_range(const float* bd, u64 len, float* mm) {
    __shared__ float lo[256], hi[256];
    u64 row = blockIdx.x;
    float a = RT_INF_F, b = -RT_INF_F;
    for (u64 j = threadIdx.x; j < len; j += blockDim.x) {
        float v = bd[row * len + j];
        a = fminf(a, v);
        b = fmaxf(b, v);
    }
    lo[threadIdx.x] = a;
    hi[threadIdx.x] = b;
    __syncthreads();
    for (u32 s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            lo[threadIdx.x] = fminf(lo[threadIdx.x], lo[threadIdx.x + s]);
            hi[threadIdx.x] = fmaxf(hi[threadIdx.x], hi[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { mm[2 * row] = lo[0]; mm[2 * row + 1] = hi[0]; }
}

// grid (parts, rows): ITK's histogram (hist zeroed by the caller): a value at or above `upper`
// is dropped; the bin is how many inner edges are <= the value (a NaN lands in bin 0).
extern "C" __global__ void ot_hist(const float* bd, u64 len, const float* mm, u32* hist) {
    __shared__ u32 h[OT_BINS];
    for (u32 t = threadIdx.x; t < OT_BINS; t += blockDim.x) h[t] = 0;
    __syncthreads();
    u64 row = blockIdx.y;
    double lo, upper, interval;
    ot_frame(mm, row, &lo, &upper, &interval);
    bool finite = isfinite(mm[2 * row]) && isfinite(mm[2 * row + 1]);
    for (u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x; finite && j < len;
         j += (u64)gridDim.x * blockDim.x) {
        double x = (double)bd[row * len + j];
        if (x >= upper) continue;
        u32 a = 0, b = OT_BINS - 1;
        while (a < b) {
            u32 m = (a + b) / 2;
            if (ot_edge(lo, interval, m + 1) <= x) a = m + 1; else b = m;
        }
        atomicAdd(h + a, 1u);
    }
    __syncthreads();
    for (u32 t = threadIdx.x; t < OT_BINS; t += blockDim.x)
        if (h[t]) atomicAdd(hist + row * OT_BINS + t, h[t]);
}

// One thread per row: the threshold (the upper edge of the best bin, as float32) and the code.
extern "C" __global__ void ot_thresh(const float* mm, const u32* hist, u32 rows, float* thr,
                                     u32* code) {
    u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    if (!(isfinite(mm[2 * row]) && isfinite(mm[2 * row + 1]))) { code[row] = 1; return; }
    double lo, upper, interval;
    ot_frame(mm, row, &lo, &upper, &interval);
    const u32* f = hist + (u64)row * OT_BINS;
    double total = 0.0, global = 0.0;
    for (u32 j = 0; j < OT_BINS; ++j) total = __dadd_rn(total, (double)f[j]);
    if (total == 0.0) { code[row] = 2; return; }
    for (u32 j = 0; j < OT_BINS; ++j) {
        double top = j + 1 == OT_BINS ? upper : ot_edge(lo, interval, j + 1);
        double mid = __ddiv_rn(__dadd_rn(ot_edge(lo, interval, j), top), 2.0);
        global = __dadd_rn(global, __dmul_rn(mid, (double)f[j]));
    }
    global = __ddiv_rn(global, total);
    double w0 = 0.0, s0 = 0.0, best = -RT_INF_D;
    u32 bk = 0;
    for (u32 k = 0; k + 1 < OT_BINS; ++k) {
        double fk = (double)f[k];
        double mid = __ddiv_rn(__dadd_rn(ot_edge(lo, interval, k), ot_edge(lo, interval, k + 1)), 2.0);
        w0 = __dadd_rn(w0, fk);
        s0 = __dadd_rn(s0, __dmul_rn(mid, fk));
        double w1 = __dsub_rn(total, w0);
        double m0 = w0 > 0.0 ? __ddiv_rn(s0, w0) : 0.0;
        double m1 = w1 > 0.0 ? __ddiv_rn(__dsub_rn(__dmul_rn(global, total), s0), w1) : 0.0;
        double var = __ddiv_rn(__dadd_rn(__dmul_rn(__dmul_rn(w0, m0), m0),
                                         __dmul_rn(__dmul_rn(w1, m1), m1)), total);
        if (var > best) { best = var; bk = k; }
    }
    double t = bk + 1 == OT_BINS ? upper : ot_edge(lo, interval, bk + 1);
    thr[row] = __double2float_rn(t);
    code[row] = 0;
}

// grid (chunks, rows): how many of each chunk's values lie below the row's threshold, and
// whether any of them is non-zero (nz zeroed by the caller).
extern "C" __global__ void ot_count(const float* bd, u64 len, const float* thr, const u32* code,
                                    u32 nchunk, u32* counts, u32* nz) {
    __shared__ u32 c;
    if (threadIdx.x == 0) c = 0;
    __syncthreads();
    u64 row = blockIdx.y, base = (u64)blockIdx.x * OT_CHUNK;
    float t = thr[row];
    u32 mine = 0, any = 0;
    if (code[row] == 0)
        for (u64 j = base + threadIdx.x; j < len && j < base + OT_CHUNK; j += blockDim.x) {
            float v = bd[row * len + j];
            if (v < t) { ++mine; any |= v != 0.0f; }
        }
    atomicAdd(&c, mine);
    if (any) atomicOr(nz + row, 1u);
    __syncthreads();
    if (threadIdx.x == 0) counts[(u64)row * nchunk + blockIdx.x] = c;
}

// One thread per row: the chunks' exclusive offsets, the kept count, and numpy's pairwise
// program over that count (leaves (start, n), ops as pad.rs `program`).
extern "C" __global__ void ot_plan(u32* counts, u32 nchunk, u32 rows, u32 maxleaf, u32* kept,
                                   u32* leaf, u32* nleaf, int* ops, u32* nops) {
    u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    u32* c = counts + (u64)row * nchunk;
    u32 run = 0;
    for (u32 k = 0; k < nchunk; ++k) { u32 v = c[k]; c[k] = run; run += v; }
    kept[row] = run;
    u32 s[48], n[48];
    int st[48], sp = 0;
    u32 nl = 0, no = 0;
    u32* lf = leaf + 2 * (u64)row * maxleaf;
    int* op = ops + 2 * (u64)row * maxleaf;
    s[0] = 0; n[0] = run; st[0] = 0; sp = 1;
    while (sp > 0) {
        int f = sp - 1;
        if (n[f] <= 128) {
            op[no++] = (int)nl;
            lf[2 * nl] = s[f]; lf[2 * nl + 1] = n[f]; ++nl;
            --sp;
            continue;
        }
        u32 h = n[f] / 2 - (n[f] / 2) % 8;
        if (st[f] == 0) { st[f] = 1; s[sp] = s[f]; n[sp] = h; st[sp] = 0; ++sp; }
        else if (st[f] == 1) { st[f] = 2; s[sp] = s[f] + h; n[sp] = n[f] - h; st[sp] = 0; ++sp; }
        else { op[no++] = -1; --sp; }
    }
    nleaf[row] = nl;
    nops[row] = no;
}

// grid (chunks, rows), blockDim 256: the values below the threshold, in order, at the chunk's
// offset (8 consecutive values per thread, a block scan over the threads' counts).
extern "C" __global__ void ot_scatter(const float* bd, u64 len, const float* thr, const u32* code,
                                      const u32* counts, u32 nchunk, float* kept) {
    __shared__ u32 scan[256];
    u64 row = blockIdx.y, base = (u64)blockIdx.x * OT_CHUNK + 8 * threadIdx.x;
    float t = thr[row];
    bool live = code[row] == 0;
    u32 mine = 0;
    for (u32 q = 0; live && q < 8; ++q) {
        u64 j = base + q;
        if (j < len && bd[row * len + j] < t) ++mine;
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
    for (u32 q = 0; live && q < 8; ++q) {
        u64 j = base + q;
        if (j < len) {
            float v = bd[row * len + j];
            if (v < t) kept[row * len + at++] = v;
        }
    }
}

// grid over (maxleaf, rows): each live leaf's pairwise block sum.
extern "C" __global__ void ot_leaf(const float* kept, u64 len, const u32* leaf, const u32* nleaf,
                                   const u32* nz, u32 maxleaf, u32 rows, float* sums) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (u64)maxleaf * rows) return;
    u64 row = g / maxleaf, l = g % maxleaf;
    if (!nz[row] || l >= nleaf[row]) return;
    const u32* lf = leaf + 2 * row * maxleaf;
    sums[g] = pd_block_sum(kept + row * len + lf[2 * l], lf[2 * l + 1]);
}

// One thread per row: fill = the kept values' mean when one is non-zero (else the border mean
// already in fill), NaN on a refused row.
extern "C" __global__ void ot_fill(const float* sums, const int* ops, const u32* nops,
                                   const u32* nz, const u32* kept, const u32* code, u32 maxleaf,
                                   u32 rows, float* fill) {
    u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    if (code[row]) { fill[row] = RT_NAN_F; return; }
    if (!nz[row]) return;
    float s = pd_replay(sums + (u64)row * maxleaf, ops + 2 * (u64)row * maxleaf, nops[row]);
    fill[row] = rt_canon(__fdiv_rn(s, __uint2float_rn(kept[row])));
}

// One thread per item: its first refused channel's code (0 when none).
extern "C" __global__ void ot_status(const u32* code, u32 b, u32 c, int* status) {
    u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= b) return;
    int s = 0;
    for (u32 j = 0; j < c && !s; ++j) s = (int)code[k * c + j];
    status[k] = s;
}
