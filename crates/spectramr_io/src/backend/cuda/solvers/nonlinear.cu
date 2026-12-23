// The nonlinear lane's kernels.

// n elements of each item, at `from` of x's nx to `to` of y's ny.
extern "C" __global__ void nl_part(const float2* x, float2* y, ULL nx, ULL from, ULL ny, ULL to,
                                   ULL n, unsigned items) {
    ULL e = SV_E;
    SV_ITEMS(it, items) {
        if (e < n) y[it * ny + to + e] = x[it * nx + from + e];
    }
}

extern "C" __global__ void nl_rss(const float2* p, float2* x, ULL hw, unsigned divide, ULL n,
                                  unsigned items) {
    ULL e = SV_E;
    SV_ITEMS(it, items) {
        if (e >= n) return;
        float r = sqrtf(p[it * hw + e % hw].x);
        if (divide) r = r > 0.0f ? 1.0f / r : 0.0f;
        float2 v = x[it * n + e];
        x[it * n + e] = make_float2(v.x * r, v.y * r);
    }
}

extern "C" __global__ void nl_conj(const float2* x, float2* y, ULL n) {
    ULL e = SV_E;
    if (e < n) y[e] = make_float2(x[e].x, -x[e].y);
}

// r / sqrt(size2) into the slot of each item's basis, `each` elements per item; 0 for size2 = 0.
extern "C" __global__ void nl_keep(const float2* r, const double* size2, float2* basis, ULL each,
                                   ULL slot, ULL n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float unit = size2[it] > 0.0 ? (float)(1.0 / sqrt(size2[it])) : 0.0f;
        float2 v = r[it * n + e];
        basis[it * each + slot * n + e] = make_float2(v.x * unit, v.y * unit);
    }
}

struct NlAdd {
    __device__ __forceinline__ double2 operator()(double2 a, double2 b) const {
        return make_double2(a.x + b.x, a.y + b.y);
    }
};

// <v_j, r> of group (item, j) in float64, as the first level of `sv_fold`'s tree with two groups
// per pair: out[(2 g + part) * chunks + chunk].
extern "C" __global__ void nl_dots(const float2* basis, const float2* r, ULL each, ULL n,
                                   unsigned k, unsigned items, double* out) {
    __shared__ double2 sh[256];
    ULL c = blockIdx.x, chunks = (n + SV_CHUNK - 1) / SV_CHUNK, from = c * SV_CHUNK;
    ULL to = min(n, from + SV_CHUNK);
    for (unsigned g = blockIdx.y; g < items * k; g += gridDim.y) {
        const float2 *v = basis + (g / k) * each + (g % k) * n, *x = r + (g / k) * n;
        double2 acc = make_double2(0.0, 0.0);
        for (ULL e = from + threadIdx.x; e < to; e += blockDim.x) {
            float2 a = v[e], b = x[e];
            acc.x += (double)a.x * b.x + (double)a.y * b.y;
            acc.y += (double)a.x * b.y - (double)a.y * b.x;
        }
        double2 sum = block_fold(acc, sh, NlAdd());
        __syncthreads();
        if (threadIdx.x == 0) {
            out[2 * g * chunks + c] = sum.x;
            out[(2 * g + 1) * chunks + c] = sum.y;
        }
    }
}

// r -= sum_j coef[item][j] v_j on the active items.
extern "C" __global__ void nl_remove(const float2* basis, const double2* coef,
                                     const double* active, float2* r, ULL each, ULL n, unsigned k,
                                     unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        if (active[it] == 0.0) continue;
        float2 x = r[it * n + e];
        for (unsigned j = 0; j < k; ++j) {
            float2 v = basis[it * each + j * n + e];
            float a = (float)coef[it * k + j].x, b = (float)coef[it * k + j].y;
            x.x -= a * v.x - b * v.y;
            x.y -= a * v.y + b * v.x;
        }
        r[it * n + e] = x;
    }
}
