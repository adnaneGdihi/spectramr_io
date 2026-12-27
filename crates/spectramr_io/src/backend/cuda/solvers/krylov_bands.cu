// The derivatives of a smoothed isotropic norm and VDAMP's band statistics
// (`solvers/krylov/bands.rs`). A band is a rectangle of `bw` columns at (y, x) of planes `w` wide.

__device__ __forceinline__ double kb_abs2(float2 z) {
    return (double)z.x * z.x + (double)z.y * z.y;
}
__device__ __forceinline__ float2 kb_axpy(float2 v, float a, float2 u, float b) {
    return make_float2(v.x * a - u.x * b, v.y * a - u.y * b);
}
__device__ __forceinline__ ULL kb_at(ULL e, unsigned y, unsigned x, unsigned bw, unsigned w) {
    return (y + e / bw) * w + x + e % bw;
}

// `Curve::at` of elements (e, n + e) of each item; n is half an item.
extern "C" __global__ void kb_curve(const double* eps, const float2* u, const float2* v,
                                    float2* o, unsigned kind, ULL n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        ULL a = it * 2 * n + e, b = a + n;
        double t = kb_abs2(u[a]) + kb_abs2(u[b]) + eps[it], w = 1.0 / sqrt(t);
        float2 zero = make_float2(0.0f, 0.0f), p, q = zero;
        if (kind == 0) {
            p = kb_axpy(v[a], (float)w, zero, 0.0f);
            q = kb_axpy(v[b], (float)w, zero, 0.0f);
        } else if (kind == 1) {
            double k = (double)u[a].x * v[a].x + (double)u[a].y * v[a].y +
                       (double)u[b].x * v[b].x + (double)u[b].y * v[b].y;
            k *= w * w * w;
            p = kb_axpy(v[a], (float)w, u[a], (float)k);
            q = kb_axpy(v[b], (float)w, u[b], (float)k);
        } else {
            p = make_float2((float)(kind == 2 ? w : sqrt(sqrt(t))), 0.0f);
        }
        o[a] = p;
        o[b] = q;
    }
}

struct KbSpread {
    const float *spectra, *a, *c;
    const float2* z;
    ULL n;
    unsigned bands, own;
    __device__ __forceinline__ double operator()(unsigned g, ULL k) const {
        unsigned it = g / bands;
        ULL at = own ? it * n + k : k;
        return (double)spectra[(g % bands) * n + k] * ((double)a[at] * kb_abs2(z[it * n + k]) + c[at]);
    }
};

// tau of group (item, band).
extern "C" __global__ void kb_spread(const float* spectra, const float* a, const float* c,
                                     unsigned own, const float2* z, ULL n, unsigned bands,
                                     unsigned items, double* out) {
    KbSpread f = {spectra, a, c, z, n, bands, own};
    sv_reduce(f, FoldAdd(), n, items * bands, out);
}

struct KbCost {
    const float2* r;
    const double* tau;
    double top;
    ULL each;
    unsigned b, bands, y, x, bw, w, grid;
    __device__ __forceinline__ double operator()(unsigned g, ULL e) const {
        unsigned it = g / grid, j = g % grid;
        double v = tau[it * bands + b], t = (double)(j + 1) / grid * top * sqrt(v);
        double a = sv_abs(r[it * each + kb_at(e, y, x, bw, w)]);
        return a > t ? t * t + 2.0 * v - t * v / a : a * a;
    }
};

// The complex SURE of group (item, threshold) over the n elements of a band, without -n tau.
extern "C" __global__ void kb_cost(const float2* r, const double* tau, double top, ULL each,
                                   unsigned b, unsigned bands, unsigned y, unsigned x, unsigned bw,
                                   unsigned w, unsigned grid, ULL n, unsigned items, double* out) {
    KbCost f = {r, tau, top, each, b, bands, y, x, bw, w, grid};
    sv_reduce(f, FoldAdd(), n, items * grid, out);
}

// The threshold of least cost, the first of equals.
extern "C" __global__ void kb_pick(const double* cost, const double* tau, double top, unsigned b,
                                   unsigned bands, unsigned grid, double* t, unsigned items) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    SV_ITEMS(it, items) {
        unsigned at = 0;
        for (unsigned j = 1; j < grid; ++j) {
            if (cost[(ULL)it * grid + j] < cost[(ULL)it * grid + at]) at = j;
        }
        t[it * bands + b] = (double)(at + 1) / grid * top * sqrt(tau[it * bands + b]);
    }
}

// g = r soft-thresholded on the band.
extern "C" __global__ void kb_soft(const float2* r, const double* t, float2* g, ULL each,
                                   unsigned b, unsigned bands, unsigned y, unsigned x, unsigned bw,
                                   unsigned w, ULL n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    ULL p = kb_at(e, y, x, bw, w);
    SV_ITEMS(it, items) {
        float2 z = r[it * each + p];
        double a = sv_abs(z), lim = t[it * bands + b];
        float k = a > lim ? (float)(1.0 - lim / a) : 0.0f;
        g[it * each + p] = make_float2(z.x * k, z.y * k);
    }
}

struct KbMean {
    const float2 *r, *g;
    const double *t, *alpha;
    ULL each, n;
    unsigned b, bands, y, x, bw, w, what;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        ULL p = it * each + kb_at(e, y, x, bw, w);
        float2 z = r[p];
        if (what == 0) {
            double a = sv_abs(z), lim = t[it * bands + b];
            return a > lim ? (1.0 - lim / (2.0 * a)) / n : 0.0;
        }
        float2 d = kb_axpy(g[p], 1.0f, z, (float)alpha[it]);
        return what == 1 ? (double)z.x * d.x + (double)z.y * d.y : kb_abs2(d);
    }
};

// what = 0: alpha, the mean derivative of the threshold; 1: Re <r, d>, 2: |d|^2, d = g - alpha r.
extern "C" __global__ void kb_mean(const float2* r, const float2* g, const double* t,
                                   const double* alpha, ULL each, unsigned b, unsigned bands,
                                   unsigned y, unsigned x, unsigned bw, unsigned w, unsigned what,
                                   ULL n, unsigned items, double* out) {
    KbMean f = {r, g, t, alpha, each, n, b, bands, y, x, bw, w, what};
    sv_reduce(f, FoldAdd(), n, items, out);
}

// next = c (g - alpha r), c = 0 where undefined, or r at alpha = 1; s holds alpha, <r, d> and |d|^2 of all items.
extern "C" __global__ void kb_next(const float2* r, const float2* g, const double* s, float2* o,
                                   ULL each, unsigned fitted, unsigned y, unsigned x, unsigned bw,
                                   unsigned w, ULL n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    ULL q = kb_at(e, y, x, bw, w);
    SV_ITEMS(it, items) {
        ULL p = it * each + q;
        double alpha = s[it];
        double c = fitted ? s[items + it] / s[2 * items + it] : 1.0 / (1.0 - alpha);
        float2 d = kb_axpy(g[p], 1.0f, r[p], (float)alpha);
        float k = isfinite(c) ? (float)c : 0.0f;
        o[p] = alpha >= 1.0 ? r[p] : make_float2(d.x * k, d.y * k);
    }
}
