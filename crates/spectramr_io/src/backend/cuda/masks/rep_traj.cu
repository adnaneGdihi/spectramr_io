// ComplementaryRepMasking's `radial`/`golden_angle` and `spiral` patterns on the device
// (masks/rep_draw.rs::Draw::grid over rep.rs::trajectory_m1_at): the golden ordering of M7's
// device trajectory, rotated by the stream's drawn offset, binned, first-hit ranked, then cut at
// the prefix nearest the budget. Phases (r2t_*): prep builds each slot's grid, init sets the
// first-hit table, first scatters the samples (one thread each), pick selects the prefix and
// writes M1 (or the independent M2), finish derives M2. Needs rep2d.cu, traj.cu and sincos.cu.
#define RT_WORDS(hw) (R2_WORDS(hw) + (hw))
#define RT_TWO_PI 6.2831855f
#define RT_ONE_PI 3.141592653589793

// Stream::fill_uniform_f64 at draw 0 (domain 4): 53 bits of the first word, times 2^-53.
__device__ double rt_unit(u64 seed) {
    u32 c[4] = {0u, 0u, 4u, 0u};
    philox(c, (u32)seed, (u32)(seed >> 32));
    return __dmul_rn((double)((((u64)c[0] << 32) | c[1]) >> 11), 1.1102230246251565e-16);
}

__device__ __forceinline__ u32* rt_order(u32* scratch, u64 slot, u32 hw) {
    return scratch + slot * RT_WORDS(hw);
}
__device__ __forceinline__ int* rt_first(u32* scratch, u64 slot, u32 hw) {
    return (int*)(scratch + slot * RT_WORDS(hw) + R2_WORDS(hw));
}
__device__ __forceinline__ u8* rt_grid(u32* scratch, u64 slot, u32 hw) {
    return (u8*)(rt_order(scratch, slot, hw) + 2 * hw);
}

extern "C" __global__ void r2t_prep(const u32* flags, double* ach, int* st, u32* scratch, u32 nb,
                                    u32 s, u32 h, u32 w, double r, u32 r0, u32 r1, u32 c0,
                                    u32 c1) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= nb * s) return;
    u32 hw = h * w;
    u8 *g = rt_grid(scratch, slot, hw), *c = g + hw;
    const u32* sup = flags + (u64)slot * w;
    u32 n_grid = 0, n_cal = 0;
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            bool on = sup[x] != 0, cal = on && y >= r0 && y < r1 && x >= c0 && x < c1;
            g[y * w + x] = on;
            c[y * w + x] = cal;
            n_grid += on;
            n_cal += cal;
        }
    long long count = __double2ll_rn(__ddiv_rn((double)n_grid, r));
    if (count < 0) count = 0;
    ach[slot] = 0.0;
    st[slot] = (long long)n_cal >= count ? 2 : 0;
}

extern "C" __global__ void r2t_init(const int* st, u32* scratch, u32 nb, u32 s, u32 hw, u64 n) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)nb * s * hw) return;
    u64 slot = i / hw;
    if (st[slot] == 0) rt_first(scratch, slot, hw)[i % hw] = (int)n;
}

// The bin of coordinate k on an axis of n bins (traj.rs::bin_indices).
__device__ __forceinline__ int rt_bin(float k, u32 n) {
    float v = __fmul_rn(__fadd_rn(__fdiv_rn(k, RT_TWO_PI), 0.5f), (float)n);
    return (int)fminf(fmaxf(rintf(v), 0.0f), (float)(n - 1));
}

// Sample i of slot's ordering rotated by the offset drawn from stream key `which`, scattered into
// the first-hit table (a smaller sample index wins).
extern "C" __global__ void r2t_first(const u64* keys, const int* st, u32* scratch, u32 nb, u32 s,
                                     u32 h, u32 w, u32 which, u32 kind, u64 per, u64 lines, u64 n,
                                     float ga, double gstep, float turns, float tt, float half,
                                     float lin, float one_m) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (u32 slot = blockIdx.y; slot < nb * s; slot += gridDim.y) {
        if (st[slot] != 0) continue;
        double off = __dmul_rn(rt_unit(keys[2 * slot + which]), RT_ONE_PI);
        float x, y;
        tj_point(kind, 1u, per, lines, i, ga, gstep, turns, tt, half, lin, one_m, &x, &y);
        if (off != 0.0) {
            double sd, cd;
            rt_sincos_d(off, &sd, &cd);
            float sn = __double2float_rn(sd), cs = __double2float_rn(cd);
            float rx = __fadd_rn(__fmul_rn(cs, x), __fmul_rn(-sn, y));
            float ry = __fadd_rn(__fmul_rn(sn, x), __fmul_rn(cs, y));
            x = rx;
            y = ry;
        }
        atomicMin(rt_first(scratch, slot, h * w) + rt_bin(y, h) * w + rt_bin(x, w), (int)i);
    }
}

// Mask of the prefix `smp` over the grid: hit before smp, or calibration, or unsupported; & grid.
__device__ u32 rt_count(const int* first, const u8* g, const u8* c, u32 hw, long long smp) {
    u32 on = 0;
    for (u32 i = 0; i < hw; ++i) on += g[i] && (first[i] < smp || c[i]);
    return on;
}

// M1 (which 0, into m1) or the independent M2 (which 1, into m2) of every ok slot. Status: 3 the
// achieved R is off, 5 the ordering cannot reach the budget.
extern "C" __global__ void r2t_pick(u8* m1, u8* m2, double* ach, int* st, u32* scratch, u32 nb,
                                    u32 s, u32 h, u32 w, double r, u64 n, u64 quantum, u32 which) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= nb * s || st[slot] != 0) return;
    u32 hw = h * w;
    u8 *g = rt_grid(scratch, slot, hw), *c = g + hw;
    const int* first = rt_first(scratch, slot, hw);
    u32 n_grid = 0, n_cal = 0, core_bins = 0, hits = 0;
    for (u32 i = 0; i < hw; ++i) {
        n_grid += g[i];
        n_cal += c[i];
        bool core = c[i] || !g[i];
        core_bins += core;
        hits += !core && first[i] < (long long)n;
    }
    long long count = __double2ll_rn(__ddiv_rn((double)n_grid, r));
    if (count < 0) count = 0;
    double fraction = __ddiv_rn((double)(count + (hw - n_grid)), (double)hw);
    long long need = (long long)ceil(__dsub_rn(__dmul_rn(fraction, (double)hw), 1e-9)) - core_bins;
    long long reach = 0;
    if (need > 0) {
        if (need > (long long)hits) { st[slot] = 5; return; }
        long long lo = 0, hi = (long long)n - 1;  // smallest T with `need` non-core hits <= T
        while (lo < hi) {
            long long mid = lo + (hi - lo) / 2, got = 0;
            for (u32 i = 0; i < hw; ++i) got += !(c[i] || !g[i]) && first[i] <= mid;
            if (got >= need) hi = mid; else lo = mid + 1;
        }
        reach = (lo + 1 + (long long)quantum - 1) / (long long)quantum * (long long)quantum;
    }
    long long low = reach >= (long long)quantum ? reach - (long long)quantum : 0;
    u32 on0 = rt_count(first, g, c, hw, reach), on1 = rt_count(first, g, c, hw, low);
    u32 gap0 = on0 > count ? on0 - (u32)count : (u32)count - on0;
    u32 gap1 = on1 > count ? on1 - (u32)count : (u32)count - on1;
    long long pick = gap1 < gap0 ? low : reach;
    u32 on = gap1 < gap0 ? on1 : on0;
    u8* out = (which ? m2 : m1) + (u64)slot * hw;
    for (u32 i = 0; i < hw; ++i) out[i] = g[i] && (first[i] < pick || c[i]);
    if (which == 0) {
        double achieved = __ddiv_rn((double)n_grid, (double)on);
        if (fabs(__dsub_rn(__ddiv_rn(achieved, r), 1.0)) > R2_TOLERANCE) { st[slot] = 3; return; }
        ach[slot] = achieved;
    }
}

extern "C" __global__ void r2t_finish(const u64* keys, const int* st, const u8* m1, u8* m2,
                                      u32* scratch, u32 nb, u32 s, u32 hw, double r, u32 mode) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= nb * s || st[slot] != 0) return;
    u8 *g = rt_grid(scratch, slot, hw), *c = g + hw;
    u32* order = rt_order(scratch, slot, hw);
    r2_second(mode, g, c, m1 + (u64)slot * hw, m2 + (u64)slot * hw, hw, r, keys[2 * slot + 1],
              order, order + hw);
}
