// The samples' kernels of the non-Cartesian lane; the NUFFT and Toeplitz ones are their owners'.

extern "C" __global__ void nc_square(const float* w, float* y, ULL n) {
    ULL e = SV_E;
    if (e < n) y[e] = w[e] * w[e];
}

extern "C" __global__ void nc_sqrt(const float* w, float* y, ULL n) {
    ULL e = SV_E;
    if (e < n) y[e] = sqrtf(w[e]);
}

// The pairwise Toeplitz kernels of the segments of an off-resonance operator
// (`kernels/nufft/toeplitz_tiles.rs`): a coil plane has `l` grids `(2h, 2w)`.
#define NC_MOST 16

__device__ __forceinline__ float2 nc_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
// a conj(b) + c.
__device__ __forceinline__ float2 nc_back(float2 a, float2 b, float2 c) {
    return make_float2(fmaf(a.x, b.x, fmaf(a.y, b.y, c.x)), fmaf(a.y, b.x, fmaf(-a.x, b.y, c.y)));
}

// conj(b_l) b_m.
extern "C" __global__ void nc_pair(const float2* p, const float2* q, float2* y, ULL n) {
    ULL e = SV_E;
    if (e < n) y[e] = nc_back(q[e], p[e], make_float2(0.f, 0.f));
}

// p_m x on the zero grids of `n` coil planes from plane `first` of all.
extern "C" __global__ void nc_pad(const float2* x, const float2* phase, float2* g, unsigned first,
                                  unsigned coils, unsigned l, unsigned h, unsigned w, unsigned n) {
    ULL e = SV_E, cells = 4ull * h * w, hw = (ULL)h * w;
    if (e >= cells) return;
    unsigned r = (unsigned)(e / (2 * w)), c = (unsigned)(e % (2 * w));
    ULL at = (ULL)r * w + c;
    SV_ITEMS(k, n * l) {
        unsigned plane = k / l;
        g[k * cells + e] =
            r < h && c < w
                ? nc_mul(x[plane * hw + at], phase[((first + plane) / coils * (ULL)l + k % l) * hw + at])
                : make_float2(0.f, 0.f);
    }
}

// z_l = sum_m K_{l m} z_m with K_{m l} = conj(K_{l m}), the pairs l <= m row by row.
extern "C" __global__ void nc_mix(const float2* khat, float2* g, ULL cells, unsigned l, unsigned n) {
    ULL e = SV_E;
    if (e >= cells) return;
    SV_ITEMS(plane, n) {
        float2 *z = g + (ULL)plane * l * cells + e, v[NC_MOST], sum[NC_MOST];
        const float2* k = khat + e;
        for (unsigned i = 0; i < l; ++i) {
            v[i] = z[i * cells];
            sum[i] = make_float2(0.f, 0.f);
        }
        for (unsigned i = 0; i < l; ++i)
            for (unsigned m = i; m < l; ++m, k += cells) {
                float2 a = *k, y = nc_mul(a, v[m]);
                sum[i] = make_float2(sum[i].x + y.x, sum[i].y + y.y);
                if (m > i) sum[m] = nc_back(v[i], a, sum[m]);
            }
        for (unsigned i = 0; i < l; ++i) z[i * cells] = sum[i];
    }
}

// sum_l conj(p_l) z_l on the corner of the grids.
extern "C" __global__ void nc_crop(float2* y, const float2* phase, const float2* g, unsigned first,
                                   unsigned coils, unsigned l, unsigned h, unsigned w, unsigned n) {
    ULL e = SV_E, cells = 4ull * h * w, hw = (ULL)h * w;
    if (e >= hw) return;
    ULL at = e / w * 2 * w + e % w;
    SV_ITEMS(plane, n) {
        const float2* p = phase + (first + plane) / coils * (ULL)l * hw + e;
        float2 sum = make_float2(0.f, 0.f);
        for (unsigned i = 0; i < l; ++i)
            sum = nc_back(g[((ULL)plane * l + i) * cells + at], p[i * hw], sum);
        y[plane * hw + e] = rt_canon(sum);
    }
}
