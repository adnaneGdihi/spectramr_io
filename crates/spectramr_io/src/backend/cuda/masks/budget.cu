// The acquired-line budget on the device (masks/budget.rs, #2160): the fixed ranking of a nested
// cascade, the per-rung counts of a sample's acquired set and the lines each sample keeps.
// Ranking keys are i64 and sort descending, equal keys by ascending unit, as the host's
// `best_first`. A datum the host raises on lands in the item's `status`.
#define B_STEP 1
#define B_ORDER 2

// An i64 key as an ascending sort key that puts the largest first.
__device__ __forceinline__ u64 desc_key(i64 key) { return ~((u64)key ^ 0x8000000000000000ull); }

// first_drop of every unit of a (t, n) cascade: the first rung that lacks it, else t.
extern "C" __global__ void bd_drops(const u8* cas, u32 t, u32 n, u32* fd) {
    u32 u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;
    u32 f = t;
    for (u32 s = 0; s < t; ++s)
        if (!cas[(u64)s * n + u]) { f = s; break; }
    fd[u] = f;
}

// rank_lines (bins = 0, n = h) and rank_bins (bins = 1, a (h, w) plane, `core` or null) keys.
extern "C" __global__ void bd_keys(const u32* fd, const u8* core, u32 t, u32 h, u32 w, u32 bins, u64* keys,
                                   u32* vals, u32 pad) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pad) return;
    u32 n = bins ? h * w : h;
    u64 key = MAXKEY;
    if (i < n) {
        i64 k;
        if (!bins) {
            i64 d = (i64)i - (i64)(n / 2);
            k = (i64)fd[i] * 2 * (i64)n + (2 * (i64)n - 1 - (d < 0 ? -d : d));
        } else {
            i64 y = (i64)(i / w) - (i64)(h / 2), x = (i64)(i % w) - (i64)(w / 2);
            i64 my = imax(h / 2, h - 1 - h / 2), mx = imax(w / 2, w - 1 - w / 2);
            i64 span = my * my + mx * mx + 1, dist = y * y + x * x;
            i64 c = core ? (core[i] ? 1 : 0) : 0;
            k = (c * ((i64)t + 1) + (i64)fd[i]) * span + (span - 1 - dist);
        }
        key = desc_key(k);
    }
    keys[i] = key;
    vals[i] = i;
}

// Blocks 0..t count the kept units of each rung; block t writes the order and the core.
extern "C" __global__ void bd_rank_out(const u32* vals, const u8* cas, const u8* core_in, u32 t, u32 n,
                                       u32 bins, i64* order, i64* kept, u8* core_out) {
    if (blockIdx.x < t) {
        const u8* row = cas + (u64)blockIdx.x * n;
        u32 part = 0;
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) part += row[i] ? 1u : 0u;
        u32 s = block_sum(part);
        if (threadIdx.x == 0) kept[blockIdx.x] = (i64)s;
        return;
    }
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) order[i] = (i64)vals[i];
    if (bins) {
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) core_out[i] = (core_in && core_in[i]) ? 1 : 0;
        return;
    }
    // The ACS core: the run of kept lines around the centre line at the top rung.
    const u8* top = cas + (u64)(t - 1) * n;
    __shared__ i64 run[2];
    if (threadIdx.x == 0) {
        i64 c = n / 2, left = 0, right = 0;
        for (i64 l = c; l >= 0 && top[l]; --l) ++left;
        for (i64 l = c; l < (i64)n && top[l]; ++l) ++right;
        run[0] = c - left; run[1] = c + right;
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) core_out[i] = ((i64)i > run[0] && (i64)i < run[1]) ? 1 : 0;
}

// n_acquired of every sample: block b counts row b of (b, n).
extern "C" __global__ void bd_acq(const u8* acq, u32 n, i64* nacq) {
    const u8* row = acq + (u64)blockIdx.x * n;
    u32 part = 0;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) part += row[i] ? 1u : 0u;
    u32 s = block_sum(part);
    if (threadIdx.x == 0) nacq[blockIdx.x] = (i64)s;
}

// acquired_budget: table (b, t) = round(kept_t n_acquired / n) in float32, lifted top-down when
// `strict` so that distinct rungs keep distinct counts.
extern "C" __global__ void bd_counts(const i64* kept, const i64* nacq, i64 n, u32 t, u32 b, u32 strict,
                                     i64* table) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    i64* row = table + (u64)s * t;
    i64 a = nacq[s], groups = 0;
    for (u32 i = 0; i < t; ++i) {
        row[i] = (i64)rintf(__fdiv_rn(__ll2float_rn(kept[i] * a), __ll2float_rn(n)));
        if (i > 0 && kept[i] < kept[i - 1]) ++groups;
    }
    if (!strict) return;
    i64 top = -0x7FFFFFFFFFFFFFFFll - 1, g = groups;
    for (u32 i = t; i-- > 0;) {
        top = imax(top, row[i] + g);
        row[i] = top - g;
        if (i > 0 && kept[i] < kept[i - 1]) --g;
    }
}

// The sample's lines in ranked order that it acquired, up to its budget, scattered to `out`.
__device__ void take_ranked(const u32* o32, const i64* o64, const u8* acq, i64 budget, u8* out, u32 n,
                            u32* fl, u32* sc) {
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) fl[i] = acq[o32 ? o32[i] : (u32)o64[i]] ? 1u : 0u;
    __syncthreads();
    block_exscan(fl, sc, n);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x)
        out[o32 ? o32[i] : (u32)o64[i]] = (fl[i] && (i64)sc[i] < budget) ? 1 : 0;
    __syncthreads();
}

// budget_lines: block b keeps sample b's lines at its rung steps[b], or reports why it cannot.
extern "C" __global__ void bd_take(const i64* order, const i64* table, const i64* steps, const u8* acq,
                                   u8* out, int* status, double* aux, u32* fl, u32* sc, u32 n, u32 t) {
    u32 b = blockIdx.x;
    u8* ob = out + (u64)b * n;
    i64 s = steps[b];
    int code = 0;
    if (s < 0 || s >= (i64)t) {
        code = B_STEP;
        if (threadIdx.x == 0) { aux[2 * b] = (double)s; aux[2 * b + 1] = (double)t; }
    }
    u32* seen = sc + (u64)b * n;
    u32 bad = 0;
    for (u32 l = threadIdx.x; l < n; l += blockDim.x) seen[l] = 0;
    __syncthreads();
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        i64 v = order[i];
        if (v < 0 || v >= (i64)n) ++bad; else atomicAdd(&seen[v], 1u);
    }
    __syncthreads();
    for (u32 l = threadIdx.x; l < n; l += blockDim.x) bad += seen[l] != 1;
    if (!code && block_sum(bad)) code = B_ORDER;
    if (code) {
        if (threadIdx.x == 0) status[b] = code;
        for (u32 l = threadIdx.x; l < n; l += blockDim.x) ob[l] = 0;
        return;
    }
    take_ranked(0, order, acq + (u64)b * n, table[(u64)b * t + s], ob, n, fl + (u64)b * n, sc + (u64)b * n);
}

// dynamic_lines keys: core, then the sample's own draw, then the owner's shuffle.
extern "C" __global__ void bd_dyn_keys(const u8* draws, const u8* core, const i64* shuffle, u32 n, u32 pad,
                                       u64* keys, u32* vals, u32 batch) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= pad || b >= batch) return;
    u64 key = MAXKEY;
    if (i < n) {
        u64 at = (u64)b * n + i;
        i64 nn = n;
        key = desc_key((core[i] ? 4 * nn : 0) + (draws[at] ? 2 * nn : 0) + shuffle[at]);
    }
    keys[(u64)b * pad + i] = key;
    vals[(u64)b * pad + i] = i;
}

extern "C" __global__ void bd_dyn_take(const u32* vals, const u8* acq, const i64* budget, u8* out, u32* fl,
                                       u32* sc, u32 n, u32 pad) {
    u32 b = blockIdx.x;
    take_ranked(vals + (u64)b * pad, 0, acq + (u64)b * n, budget[b], out + (u64)b * n, n, fl + (u64)b * n,
                sc + (u64)b * n);
}
