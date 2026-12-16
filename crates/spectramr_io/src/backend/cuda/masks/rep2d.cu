// ComplementaryRepMasking's `poisson_disk` pattern on the device (masks/rep_draw.rs::Draw::grid
// over rep.rs): one thread per (item, slice) builds the grid and calibration window, bisects the
// Poisson radius, draws M1 (and the second draw or the complement permutation) at the host's
// counters, and writes the (H, W) mask pair. Needs rng.cu and poisson.cu.
#define R2_SLOPE 3.0
#define R2_TOLERANCE 0.05
#define R2_WORDS(hw) (2u * (hw) + (3u * (hw) + 3u) / 4u)

// Stream::fill_u64 at draw i: domain 2, two words per block.
__device__ u64 r2_u64(u64 seed, u64 i) {
    u64 b = i >> 1;
    u32 c[4] = {(u32)b, (u32)(b >> 32), 2u, 0u};
    philox(c, (u32)seed, (u32)(seed >> 32));
    u32 l = (u32)(i & 1);
    return ((u64)c[2 * l] << 32) | c[2 * l + 1];
}

// m1 into `dst` from the stream `key`: its first u64 shifted right once keys the Poisson draw.
__device__ int r2_poisson(const u8* g, const u8* c, u32 h, u32 w, u32 count, u32 need, u64 key,
                          u8* dst, u32* order, u32* picked, u8* blocked) {
    double rad = po_bisect(g, c, h, w, need, R2_SLOPE, order, blocked, dst);
    u32 up;
    return po_draw(g, c, h, w, count, rad, R2_SLOPE, r2_u64(key, 0) >> 1, 0, dst, order, picked,
                   blocked, &up);
}

// M2 of the pair from M1 (`a`) by mode (0 independent: `b` already holds the second draw, 1 same,
// 2 full_target, 3 complementary), then `b |= ~grid`. `order` and `picked` are hw words each.
__device__ void r2_second(u32 mode, const u8* g, const u8* c, const u8* a, u8* b, u32 hw, double r,
                          u64 key, u32* order, u32* picked) {
    if (mode == 1) {
        for (u32 i = 0; i < hw; ++i) b[i] = a[i];
    } else if (mode == 2) {
        for (u32 i = 0; i < hw; ++i) b[i] = g[i];
    } else if (mode == 3) {  // the calibration plus the supported bins M1 lacks, subsampled
        u32 nr = 0, budget = 0;
        for (u32 i = 0; i < hw; ++i) {
            if (g[i] && !a[i]) order[nr++] = i;
            budget += a[i] && !c[i];
            b[i] = c[i];
        }
        if (r > 2.0) {
            draw_perm(key, 0, picked, nr);
            for (u32 i = 0; i < (budget < nr ? budget : nr); ++i) b[order[picked[i]]] = 1;
        } else {
            for (u32 i = 0; i < nr; ++i) b[order[i]] = 1;
        }
    }
    for (u32 i = 0; i < hw; ++i) b[i] |= g[i] == 0;
}

// Per slot status: 0, 2 the calibration window fills the budget, 3 the achieved R is off by more
// than 5%, 4 the budget exceeds the supported bins. ach = n_grid / |M1|.
extern "C" __global__ void r2_draw(const u32* flags, const u64* keys, u8* m1, u8* m2, double* ach,
                                   int* st, u32* scratch, u32 nb, u32 s, u32 h, u32 w, double r,
                                   u32 mode, u32 r0, u32 r1, u32 c0, u32 c1) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= nb * s) return;
    u32 hw = h * w;
    const u32* sup = flags + (u64)slot * w;
    u32* order = scratch + (u64)slot * R2_WORDS(hw);
    u32* picked = order + hw;
    u8 *g = (u8*)(picked + hw), *c = g + hw, *blocked = c + hw;
    u8 *a = m1 + (u64)slot * hw, *b = m2 + (u64)slot * hw;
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
    if ((long long)n_cal >= count) { st[slot] = 2; return; }
    if (r2_poisson(g, c, h, w, (u32)count, (u32)count - n_cal, keys[2 * slot], a, order, picked,
                   blocked)) { st[slot] = 4; return; }
    double achieved = __ddiv_rn((double)n_grid, (double)count);
    if (fabs(__dsub_rn(__ddiv_rn(achieved, r), 1.0)) > R2_TOLERANCE) { st[slot] = 3; return; }
    st[slot] = 0;
    ach[slot] = achieved;
    if (mode == 0) {  // independent: a second draw from the m2 stream
        if (r2_poisson(g, c, h, w, (u32)count, (u32)count - n_cal, keys[2 * slot + 1], b, order,
                       picked, blocked)) { st[slot] = 4; return; }
    }
    r2_second(mode, g, c, a, b, hw, r, keys[2 * slot + 1], order, picked);
}
