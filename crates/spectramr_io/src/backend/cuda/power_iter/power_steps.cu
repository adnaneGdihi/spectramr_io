// The power iteration on the local coil covariance (coils/power_iter.rs, power_iter_band.rs):
// the slice covariance and its reference, the covariance planes of a chunk, and the steps.
//
// A Hermitian C x C matrix is C^2 reals: row i of its lower triangle starts at i^2, with M_ij at
// i^2 + 2j (real) and i^2 + 2j + 1 (imaginary) for j < i, and M_ii at i^2 + 2i.

// g (b, c c): sum_p x x^H / (h w) of each slice, x = s z. One block per (slice, pair i >= j).
extern "C" __global__ void pi_gram(const float2* z, double* g, u32 b, u32 c, u64 hw, float s) {
    __shared__ double sh[256];
    u32 pairs = c * (c + 1) / 2, bi = blockIdx.x / pairs, pr = blockIdx.x % pairs, i = 0;
    if (bi >= b) return;
    while ((i + 1) * (i + 2) / 2 <= pr) ++i;
    u32 j = pr - i * (i + 1) / 2;
    const float2 *zi = z + ((u64)bi * c + i) * hw, *zj = z + ((u64)bi * c + j) * hw;
    double re = 0.0, im = 0.0;
    for (u64 p = threadIdx.x; p < hw; p += blockDim.x) {
        float2 u = xat(zi + p, s), v = xat(zj + p, s);
        re += (double)u.x * v.x + (double)u.y * v.y;
        im += (double)u.y * v.x - (double)u.x * v.y;
    }
    re = block_fold(re, sh, FoldAdd());
    __syncthreads();
    im = block_fold(im, sh, FoldAdd());
    if (threadIdx.x) return;
    double* out = g + (u64)bi * c * c + i * i + 2 * j;
    out[0] = re / (double)hw;
    if (i != j) out[1] = im / (double)hw;
}

// refs (b, c + 1): the unit reference of each slice (power_iter::Slice::of) and, last, its scale.
// One block per slice, one thread per coil; r and w (b, c) are workspace.
extern "C" __global__ void pi_reference(const double* gs, double2* rs, double2* ws, float2* refs,
                                        u32 b, u32 c, u32 steps) {
    __shared__ double fold;
    __shared__ u32 first;
    u32 bi = blockIdx.x, me = threadIdx.x, team = blockDim.x;
    if (bi >= b) return;
    const double* g = gs + (u64)bi * c * c;
    double2 *r = rs + (u64)bi * c, *w = ws + (u64)bi * c;
    float2* out = refs + (u64)bi * (c + 1);
    double trace = 0.0, most = 0.0;
    for (u32 i = 0; i < c; ++i) {
        double d = g[i * i + 2 * i];
        trace = __dadd_rn(trace, d);
        most = d > most ? d : most;
    }
    if (!isfinite(trace)) {
        for (u32 i = me; i <= c; i += team) out[i] = make_float2(RT_NAN_F, RT_NAN_F);
        return;
    }
    if (me == 0) {
        first = 0;
        while (first < c && !(g[first * first + 2 * first] >= 0.5 * most)) ++first;
        if (first == c) first = 0;
    }
    __syncthreads();
    for (u32 i = me; i < c; i += team) r[i] = make_double2(i == first ? 1.0 : 0.0, 0.0);
    __syncthreads();
    for (u32 it = 0; it < steps && trace > 0.0; ++it) {
        for (u32 i = me; i < c; i += team) {
            double re = 0.0, im = 0.0;
            for (u32 j = 0; j < c; ++j) {
                u32 hi = i > j ? i : j, lo = i > j ? j : i;
                const double* m = g + hi * hi + 2 * lo;
                double a = m[0], q = i == j ? 0.0 : (i > j ? m[1] : -m[1]);
                re = __dadd_rn(re, __dsub_rn(__dmul_rn(a, r[j].x), __dmul_rn(q, r[j].y)));
                im = __dadd_rn(im, __dadd_rn(__dmul_rn(a, r[j].y), __dmul_rn(q, r[j].x)));
            }
            w[i] = make_double2(re, im);
        }
        __syncthreads();
        if (me == 0) {
            double n = 0.0;
            for (u32 i = 0; i < c; ++i)
                n = __dadd_rn(n, __dadd_rn(__dmul_rn(w[i].x, w[i].x), __dmul_rn(w[i].y, w[i].y)));
            fold = __ddiv_rn(1.0, __dsqrt_rn(n));
        }
        __syncthreads();
        for (u32 i = me; i < c; i += team)
            r[i] = make_double2(__dmul_rn(w[i].x, fold), __dmul_rn(w[i].y, fold));
        __syncthreads();
    }
    for (u32 i = me; i < c; i += team)
        out[i] = make_float2(__double2float_rn(r[i].x), __double2float_rn(r[i].y));
    if (me) return;
    double scale = 1.0;
    if (trace > 0.0) {
        int half = ilogb(trace) >> 1;  // floor
        scale = ldexp(1.0, -(half < -126 ? -126 : (half > 126 ? 126 : half)));
    }
    out[c] = make_float2((float)scale, 0.0f);
}

// cov (slices, c c, rows, w): the products x x^H of the slices from b0 on, image rows from y0 on.
extern "C" __global__ void pi_products(const float2* z, const float2* refs, float* cov, u32 b0,
                                       u32 slices, u32 c, u32 h, u32 w, u32 y0, u32 rows, float s) {
    u64 hw = (u64)h * w, plane = (u64)rows * w;
    FOR(e, slices * plane) {
        u32 si = (u32)(e / plane), y = (u32)(e % plane / w), x = (u32)(e % w);
        const float2* q = xfirst(z, b0 + si, c, y0 + y, x, h, w);
        float t = refs[(u64)(b0 + si) * (c + 1) + c].x;
        float* m = cov + (u64)si * c * c * plane + e % plane;
        for (u32 i = 0; i < c; ++i) {
            float2 u = xat(q + i * hw, s);
            u = make_float2(__fmul_rn(u.x, t), __fmul_rn(u.y, t));
            for (u32 j = 0; j < i; ++j, m += 2 * plane) {
                float2 v = xat(q + j * hw, s);
                v = make_float2(__fmul_rn(v.x, t), __fmul_rn(v.y, t));
                m[0] = __fadd_rn(__fmul_rn(u.x, v.x), __fmul_rn(u.y, v.y));
                m[plane] = __fsub_rn(__fmul_rn(u.y, v.x), __fmul_rn(u.x, v.y));
            }
            m[0] = __fadd_rn(__fmul_rn(u.x, u.x), __fmul_rn(u.y, u.y));
            m += plane;
        }
    }
}

__device__ __forceinline__ float sq2(float a, float b) {
    return __fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b));
}
__device__ __forceinline__ float inverse_root(float n) {
    return n == 0.0f ? 0.0f : __fdiv_rn(1.0f, __fsqrt_rn(n));
}

// One pixel's C vectors, a column of the block's shared arrays.
struct Lane {
    float2* at;
    u32 stride;
    __device__ __forceinline__ float2& operator[](u32 i) const { return at[i * stride]; }
};

// u = R v of one pixel; m points at its value in plane 0. Returns ||u||^2.
__device__ __forceinline__ float apply(const float* m, u64 plane, u32 c, Lane v, Lane u) {
    for (u32 i = 0; i < c; ++i) {
        float2 vi = v[i];
        float ar = 0.0f, ai = 0.0f;
        for (u32 j = 0; j < i; ++j, m += 2 * plane) {
            float a = m[0], b = m[plane];
            float2 vj = v[j], uj = u[j];
            ar = __fadd_rn(ar, __fsub_rn(__fmul_rn(a, vj.x), __fmul_rn(b, vj.y)));
            ai = __fadd_rn(ai, __fadd_rn(__fmul_rn(a, vj.y), __fmul_rn(b, vj.x)));
            u[j] = make_float2(__fadd_rn(uj.x, __fadd_rn(__fmul_rn(a, vi.x), __fmul_rn(b, vi.y))),
                               __fadd_rn(uj.y, __fsub_rn(__fmul_rn(a, vi.y), __fmul_rn(b, vi.x))));
        }
        float d = m[0];
        m += plane;
        u[i] = make_float2(__fadd_rn(ar, __fmul_rn(d, vi.x)), __fadd_rn(ai, __fmul_rn(d, vi.y)));
    }
    float n = 0.0f;
    for (u32 i = 0; i < c; ++i) n = __fadd_rn(n, sq2(u[i].x, u[i].y));
    return n;
}

// Where n = ||R r||^2 <= blind tr(R)^2: u becomes the column of R of the first strongest coil.
__device__ __forceinline__ float restart_blind(const float* m, u64 plane, u32 c, float blind, Lane u,
                                               float n) {
    float trace = 0.0f, most = 0.0f;
    u32 k = 0;
    for (u32 i = 0; i < c; ++i) {
        float d = m[(i * i + 2 * i) * plane];
        trace = __fadd_rn(trace, d);
        if (i == 0 || d > most) {
            most = d;
            k = i;
        }
    }
    if (!(trace > 0.0f && n <= __fmul_rn(blind, __fmul_rn(trace, trace)))) return n;
    n = 0.0f;
    for (u32 i = 0; i < c; ++i) {
        u32 hi = i > k ? i : k, lo = i > k ? k : i;
        const float* q = m + (hi * hi + 2 * lo) * plane;
        float a = q[0], b = i == k ? 0.0f : (i > k ? q[plane] : __fsub_rn(0.0f, q[plane]));
        u[i] = make_float2(a, b);
        n = __fadd_rn(n, sq2(a, b));
    }
    return n;
}

// The maps of image rows y0 .. y0 + rows of the chunk's slices into out (B, C, H, W): `iters` steps
// from the reference, its phase taken off, unit-RSS normalised when `rss`. The planes `cov` cover
// `held` rows, from `skip` rows above y0. One pixel per thread; its vectors are in shared memory.
template <u32 N, u32 L>
__device__ __forceinline__ void steps(const float* cov, const float2* refs, float2* out, u32 b0,
                                      u32 slices, u32 c, u32 h, u32 w, u32 y0, u32 rows, u32 skip,
                                      u32 held, u32 iters, float blind, u32 rss, float rss_eps) {
    __shared__ float2 sv[N * L], su[N * L];
    Lane v = {sv + threadIdx.x, L}, u = {su + threadIdx.x, L};
    u64 hw = (u64)h * w, plane = (u64)held * w, n = (u64)rows * w;
    FOR(e, slices * n) {
        u32 si = (u32)(e / n);
        u64 p = e % n;
        const float2* r = refs + (u64)(b0 + si) * (c + 1);
        const float* m = cov + (u64)si * c * c * plane + (u64)skip * w + p;
        for (u32 i = 0; i < c; ++i) v[i] = r[i];
        for (u32 it = 0; it < iters; ++it) {
            float norm = apply(m, plane, c, v, u);
            if (it == 0) norm = restart_blind(m, plane, c, blind, u, norm);
            float inv = inverse_root(norm);
            for (u32 i = 0; i < c; ++i) v[i] = make_float2(__fmul_rn(u[i].x, inv), __fmul_rn(u[i].y, inv));
        }
        float a = 0.0f, b = 0.0f;
        for (u32 i = 0; i < c; ++i) {
            float2 q = v[i], t = r[i];
            a = __fadd_rn(a, __fadd_rn(__fmul_rn(q.x, t.x), __fmul_rn(q.y, t.y)));
            b = __fadd_rn(b, __fsub_rn(__fmul_rn(q.y, t.x), __fmul_rn(q.x, t.y)));
        }
        float f = inverse_root(sq2(a, b));
        a = f == 0.0f ? 1.0f : __fmul_rn(a, f);
        b = f == 0.0f ? 0.0f : __fsub_rn(0.0f, __fmul_rn(b, f));
        u64 at = (u64)(b0 + si) * c * hw + (u64)y0 * w + p;
        for (u32 i = 0; i < c; ++i) {
            float2 q = v[i];
            out[at + i * hw] = make_float2(__fsub_rn(__fmul_rn(q.x, a), __fmul_rn(q.y, b)),
                                           __fadd_rn(__fmul_rn(q.x, b), __fmul_rn(q.y, a)));
        }
        if (rss) unit_rss(out, at, hw, c, rss_eps);
    }
}

// pi_steps_<N>: up to N coils, L pixels per block.
#define STEPS(N, L)                                                                                \
extern "C" __global__ void __launch_bounds__(L) pi_steps_##N(                                      \
    const float* cov, const float2* refs, float2* out, u32 b0, u32 slices, u32 c, u32 h, u32 w,    \
    u32 y0, u32 rows, u32 skip, u32 held, u32 iters, float blind, u32 rss, float rss_eps) {        \
    steps<N, L>(cov, refs, out, b0, slices, c, h, w, y0, rows, skip, held, iters, blind, rss, rss_eps); \
}
STEPS(4, 256)
STEPS(8, 128)
STEPS(16, 64)
STEPS(32, 32)
STEPS(64, 32)
STEPS(128, 16)
#undef STEPS
