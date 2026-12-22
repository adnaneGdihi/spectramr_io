// The vector, reduction and scalar kernels of the solver space (`mod.rs`). A vector is
// (items, n): `blockIdx.y` strides over the items and x over one item's elements, so an element's
// arithmetic and a reduction's tree never depend on the batch. A coefficient is k * s[item], or k
// for every item when s is null.

typedef unsigned long long ULL;

#define SV_ITEMS(it, items) for (unsigned it = blockIdx.y; it < (items); it += gridDim.y)
#define SV_E (blockIdx.x * (ULL)blockDim.x + threadIdx.x)

__device__ __forceinline__ double sv_coef(const double* s, double k, unsigned item) {
    return s ? k * s[item] : k;
}
__device__ __forceinline__ double sv_abs(float2 z) {
    double a = z.x, b = z.y;
    return sqrt(a * a + b * b);
}
// Whether element e of an item lies in the (ch, cw) corner of its (h, w) plane.
__device__ __forceinline__ bool sv_in(ULL e, unsigned h, unsigned w, unsigned ch, unsigned cw) {
    if (ch == 0 || cw == 0) return false;
    unsigned p = (unsigned)(e % ((ULL)h * w));
    return p / w < ch && p % w < cw;
}

extern "C" __global__ void sv_axpby(const double* as, double ak, const float2* x, const double* bs,
                                    double bk, float2* y, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float a = (float)sv_coef(as, ak, it), b = (float)sv_coef(bs, bk, it);
        if (a == 0.f && b == 1.f) continue;
        float2 u = x[it * n + e], v = y[it * n + e];
        y[it * n + e] = make_float2(a * u.x + b * v.x, a * u.y + b * v.y);
    }
}

extern "C" __global__ void sv_scale(const double* as, double ak, float2* x, unsigned long long n,
                                    unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float a = (float)sv_coef(as, ak, it);
        if (a == 1.f) continue;
        float2 u = x[it * n + e];
        x[it * n + e] = make_float2(u.x * a, u.y * a);
    }
}

// o = p + m (p - q)
extern "C" __global__ void sv_extra(const float2* p, const float2* q, const double* ms, double mk,
                                    float2* o, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float m = (float)sv_coef(ms, mk, it);
        float2 u = p[it * n + e], v = q[it * n + e];
        o[it * n + e] = make_float2(u.x + m * (u.x - v.x), u.y + m * (u.y - v.y));
    }
}

extern "C" __global__ void sv_hold(const double* active, const float2* old, float2* x,
                                   unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        if (active[it] == 0.0) x[it * n + e] = old[it * n + e];
    }
}

// The complex soft threshold (clip = 0) or the projection on the disc (clip = 1, 0 in the corner).
extern "C" __global__ void sv_shrink(const double* ts, double tk, float2* x, unsigned h, unsigned w,
                                     unsigned ch, unsigned cw, unsigned clip, unsigned long long n,
                                     unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    bool in = sv_in(e, h, w, ch, cw);
    if (in && !clip) return;
    SV_ITEMS(it, items) {
        if (in) {
            x[it * n + e] = make_float2(0.f, 0.f);
            continue;
        }
        double t = sv_coef(ts, tk, it);
        float2 v = x[it * n + e];
        double m = sv_abs(v);
        float g = clip ? (float)(m > t ? t / m : 1.0) : (float)(m > t ? 1.0 - t / m : 0.0);
        x[it * n + e] = make_float2(v.x * g, v.y * g);
    }
}

// ---- reductions: SV_CHUNK values per block, folded pairwise, then the blocks' values again ----

#define SV_CHUNK 4096u

struct SvMax {
    __device__ __forceinline__ double operator()(double a, double b) const {
        return (a != a || a > b) ? a : b;
    }
};

// One value per (item, chunk) of f over the item's n elements into out[item * chunks + chunk].
template <typename F, typename O>
__device__ __forceinline__ void sv_reduce(F f, O op, ULL n, unsigned items, double* out) {
    __shared__ double sh[256];
    ULL c = blockIdx.x, chunks = (n + SV_CHUNK - 1) / SV_CHUNK, from = c * SV_CHUNK;
    ULL to = min(n, from + SV_CHUNK);
    SV_ITEMS(it, items) {
        double acc = 0.0;
        for (ULL e = from + threadIdx.x; e < to; e += blockDim.x) acc = op(acc, f(it, e));
        double v = block_fold(acc, sh, op);
        __syncthreads();
        if (threadIdx.x == 0) out[it * chunks + c] = v;
    }
}

struct SvDot {
    const float2 *x, *y;
    ULL n;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        float2 a = x[it * n + e], b = y[it * n + e];
        return (double)a.x * b.x + (double)a.y * b.y;
    }
};
extern "C" __global__ void sv_dot(const float2* x, const float2* y, unsigned long long n,
                                  unsigned items, double* out) {
    SvDot f = {x, y, n};
    sv_reduce(f, FoldAdd(), n, items, out);
}

struct SvDiff {
    const float2 *a, *b, *c, *d;
    ULL n;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        float2 p = a[it * n + e], q = b[it * n + e], r = c[it * n + e], s = d[it * n + e];
        return ((double)p.x - q.x) * ((double)r.x - s.x) + ((double)p.y - q.y) * ((double)r.y - s.y);
    }
};
extern "C" __global__ void sv_diff(const float2* a, const float2* b, const float2* c,
                                   const float2* d, unsigned long long n, unsigned items,
                                   double* out) {
    SvDiff f = {a, b, c, d, n};
    sv_reduce(f, FoldAdd(), n, items, out);
}

struct SvAbs {
    const float2* x;
    ULL n;
    unsigned h, w, ch, cw;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        return sv_in(e, h, w, ch, cw) ? 0.0 : sv_abs(x[it * n + e]);
    }
};
// `peak`: the largest |x|, else their sum.
extern "C" __global__ void sv_norm(const float2* x, unsigned peak, unsigned h, unsigned w,
                                   unsigned ch, unsigned cw, unsigned long long n, unsigned items,
                                   double* out) {
    SvAbs f = {x, n, h, w, ch, cw};
    if (peak) sv_reduce(f, SvMax(), n, items, out);
    else sv_reduce(f, FoldAdd(), n, items, out);
}

struct SvWeight {
    const float* w;
    ULL n;
    unsigned items;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        return fabs((double)w[(it % items) * n + e]);
    }
};
// max |w| over (witems, n) weights shared over the items.
extern "C" __global__ void sv_wpeak(const float* w, unsigned witems, unsigned long long n,
                                    unsigned items, double* out) {
    SvWeight f = {w, n, witems};
    sv_reduce(f, SvMax(), n, items, out);
}

struct SvPower {
    const float2* s;
    ULL hw;
    unsigned frames, sitems, sframes, sets, coils;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        unsigned f = (unsigned)(e / hw);
        ULL p = e % hw, plane = ((ULL)(it % sitems) * sframes + f % sframes) * sets * coils;
        double power = 0.0, first = 0.0, re = 0.0, im = 0.0;
        for (unsigned m = 0; m < sets; ++m) {
            for (unsigned c = 0; c < coils; ++c) {
                float2 v = s[(plane + m * coils + c) * hw + p];
                power = power + ((double)v.x * v.x + (double)v.y * v.y);
                if (m == 1) {
                    float2 u = s[(plane + c) * hw + p];
                    re = re + ((double)u.x * v.x + (double)u.y * v.y);
                    im = im + ((double)u.x * v.y - (double)u.y * v.x);
                }
            }
            if (m == 0) first = power;
        }
        if (sets != 2) return power;
        double half = first - power * 0.5;
        return power * 0.5 + sqrt(half * half + (re * re + im * im));
    }
};
// The largest eigenvalue of S^H S over the item's pixels, or its trace: cpu_loops.rs::largest_root.
extern "C" __global__ void sv_power(const float2* s, unsigned long long hw, unsigned frames,
                                    unsigned sitems, unsigned sframes, unsigned sets,
                                    unsigned coils, unsigned items, double* out) {
    SvPower f = {s, hw, frames, sitems, sframes, sets, coils};
    sv_reduce(f, SvMax(), hw * frames, items, out);
}

struct SvPart {
    const double* v;
    ULL n;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const { return v[it * n + e]; }
};
// The next level of the tree: (items, n) partial values.
extern "C" __global__ void sv_fold(const double* v, unsigned peak, unsigned long long n,
                                   unsigned items, double* out) {
    SvPart f = {v, n};
    if (peak) sv_reduce(f, SvMax(), n, items, out);
    else sv_reduce(f, FoldAdd(), n, items, out);
}

// ---- per-item scalars: solvers/types.rs::Op by number ----
extern "C" __global__ void sv_map(unsigned op, const double* as, double ak, const double* bs,
                                  double bk, double* out, unsigned items) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= items) return;
    double a = sv_coef(as, ak, i), b = sv_coef(bs, bk, i), r = 0.0;
    switch (op) {
        case 0: r = a + b; break;
        case 1: r = a - b; break;
        case 2: r = a * b; break;
        case 3: r = a / b; if (!(b > 0.0) || !isfinite(r)) r = 0.0; break;
        case 4: r = a > b ? a : b; break;
        case 5: r = a < b ? a : b; break;
        case 6: r = sqrt(a); break;
        case 7: r = a > b ? 1.0 : 0.0; break;
        case 8: r = b != 0.0 ? a : 0.0; break;
        case 9: r = b != 0.0 ? a : 1.0; break;
        case 10: r = (1.0 + sqrt(1.0 + 4.0 * a * a)) / 2.0; break;
        case 11: r = (a - 1.0) / b; break;
        case 12: r = a != 0.0 ? a : b; break;
        case 13: r = a == 0.0 ? 1.0 : 0.0; break;
        case 14: r = !isfinite(a) ? 3.0 : (a <= b ? 1.0 : 0.0); break;
        case 15: r = !isfinite(a) || !isfinite(b) ? 3.0 : (a > 0.0 ? 0.0 : (b > 0.0 ? 2.0 : 1.0)); break;
        default: r = RT_NAN_D;
    }
    out[i] = r;
}
