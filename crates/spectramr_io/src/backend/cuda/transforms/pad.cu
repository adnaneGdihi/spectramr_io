
// ---- Border-mean defaults (transforms/cuda/pad.rs, transforms/pad_value.rs `mean`) ----
// pd_borders: each row's (item, channel) border voxels in pad_value::borders order (faces z, y,
// x; both ends; an axis of length 1 repeated). pd_leaf: numpy's pairwise blocks (<= 128 values,
// 8 accumulators). pd_tree: one thread per row replays the recursion's additions (ops >= 0 push
// a leaf, -1 adds the top two), then divides by the count in float32.
extern "C" __global__ void pd_borders(const float* x, float* bd, u32 nx, u32 ny, u32 nz,
                                      u64 len, u64 total) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    u64 row = g / len, j = g % len, a = (u64)nx * ny, b = (u64)nx * nz;
    u32 i, y, z;
    if (j < 2 * a) {
        z = j < a ? 0 : nz - 1; j %= a; y = (u32)(j / nx); i = (u32)(j % nx);
    } else if (j < 2 * a + 2 * b) {
        j -= 2 * a; y = j < b ? 0 : ny - 1; j %= b; z = (u32)(j / nx); i = (u32)(j % nx);
    } else {
        j -= 2 * a + 2 * b; u64 c = (u64)ny * nz;
        i = j < c ? 0 : nx - 1; j %= c; z = (u32)(j / ny); y = (u32)(j % ny);
    }
    bd[g] = x[row * (u64)nx * ny * nz + ((u64)i * ny + y) * nz + z];
}
extern "C" __global__ void pd_leaf(const float* bd, const u32* leaf, u32 nleaf, u64 len,
                                   u32 rows, float* sums) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (u64)nleaf * rows) return;
    u64 row = g / nleaf, l = g % nleaf;
    const float* a = bd + row * len + leaf[2 * l];
    u32 n = leaf[2 * l + 1];
    float res = 0.0f;
    if (n < 8) {
        for (u32 k = 0; k < n; ++k) res = __fadd_rn(res, a[k]);
    } else {
        float r[8];
        for (int k = 0; k < 8; ++k) r[k] = a[k];
        u32 i = 8;
        for (; i < n - n % 8; i += 8)
            for (int k = 0; k < 8; ++k) r[k] = __fadd_rn(r[k], a[i + k]);
        res = __fadd_rn(__fadd_rn(__fadd_rn(r[0], r[1]), __fadd_rn(r[2], r[3])),
                        __fadd_rn(__fadd_rn(r[4], r[5]), __fadd_rn(r[6], r[7])));
        for (; i < n; ++i) res = __fadd_rn(res, a[i]);
    }
    sums[g] = res;
}
extern "C" __global__ void pd_tree(const float* sums, const int* ops, u32 nops, u32 nleaf,
                                   u32 rows, float count, float* fill) {
    u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float st[64];
    int top = 0;
    for (u32 k = 0; k < nops; ++k) {
        int o = ops[k];
        if (o >= 0) { st[top++] = sums[(u64)row * nleaf + o]; }
        else { float r = st[--top]; st[top - 1] = __fadd_rn(st[top - 1], r); }
    }
    fill[row] = rt_canon(__fdiv_rn(st[0], count));
}
