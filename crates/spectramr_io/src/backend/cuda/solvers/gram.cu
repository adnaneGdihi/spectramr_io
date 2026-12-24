// S^H F^H W F S in as few passes as the weights allow (gram.rs), for one length GR_N along the
// transformed axis: GR_LINES lines per block, radices GR_STAGES (one per 5 bits, the first lowest).
//
// A block's lines are its only shared memory, so that a P100 holds six blocks per SM. A stage has
// one butterfly per thread, reads all of its inputs before it writes any output and runs in place.
// The inverse is the conjugate of the forward DFT of the conjugate: gr_weigh conjugates once and the
// combination once more.

#define GR_BLOCK 256u
#define GR_ALL (GR_N * GR_LINES)
// Elements of the lines one thread holds, and of one line.
#define GR_MINE ((GR_ALL + GR_BLOCK - 1u) / GR_BLOCK)
#define GR_SLOTS ((GR_N + GR_BLOCK - 1u) / GR_BLOCK)
#define GR_SETS 2u

// exp(-2 pi i q k step / GR_N) for q < R from its powers of two: three table reads for R = 8.
template <int R> __device__ __forceinline__ void gr_turn(float2* v, const float2* tw, unsigned at) {
    float2 w[R];
#pragma unroll
    for (int q = 1; q < R; ++q) {
        int top = q >= 8 ? 8 : q >= 4 ? 4 : q >= 2 ? 2 : 1;
        w[q] = q == top ? __ldg(tw + q * at) : gr_mul(w[top], w[q - top]);
        v[q] = gr_mul(v[q], w[q]);
    }
}

template <unsigned NS, unsigned CODE> struct Stages {
    __device__ __forceinline__ static void run(float2* a, const float2* tw, unsigned lines) {
        const unsigned R = CODE & 31u, m = GR_N / R;
        unsigned line = threadIdx.x / m, j = threadIdx.x % m, k = j % NS;
        bool on = line < lines;
        float2 v[R];
        a += line * GR_N;
        if (on) {
#pragma unroll
            for (unsigned q = 0; q < R; ++q) v[q] = a[j + q * m];
            if (NS > 1) gr_turn<R>(v, tw, k * (m / NS));
            Dft<R, 1>::run(v, tw, GR_N);
        }
        __syncthreads();
        if (on) {
#pragma unroll
            for (unsigned q = 0; q < R; ++q) a[(j - k) * R + k + q * NS] = v[q];
        }
        __syncthreads();
        Stages<NS * R, (CODE >> 5)>::run(a - line * GR_N, tw, lines);
    }
};
template <unsigned NS> struct Stages<NS, 0u> {
    __device__ __forceinline__ static void run(float2*, const float2*, unsigned) {}
};
#define gr_fft(a, tw, lines) Stages<1u, GR_STAGES>::run(a, tw, lines)

// Every element e = l GR_N + k of `lines` lines that this thread holds, the i-th of them.
#define GR_EACH(i, l, k, lines)                                                                  \
    for (unsigned i = 0, e_ = threadIdx.x, l = e_ / GR_N, k = e_ % GR_N; e_ < GR_N * (lines);    \
         e_ += GR_BLOCK, ++i, l = e_ / GR_N, k = e_ % GR_N)

struct Gram {
    const float2 *s, *x;
    const float *w, *kinds;
    ULL hw;
    // Element k of line b lies at k ks + b ls.
    unsigned ks, ls;
    unsigned coils, sets, frames, sitems, sframes, witems, wframes;

    __device__ __forceinline__ ULL weight(unsigned q) const { return sv_lead(q, frames, witems, wframes); }
    __device__ __forceinline__ const float2* maps(unsigned q) const {
        return s ? s + sv_lead(q, frames, sitems, sframes) * sets * coils * hw : 0;
    }
    // sum_m S_{m,c} x_m at element p of image plane set q; `held` keeps the factors.
    __device__ __forceinline__ float2 expand(const float2* m, unsigned q, unsigned c, ULL p,
                                             float2* held) const {
        const float2* v = x + (ULL)q * sets * hw + p;
        if (!m) return *v;
        held[0] = m[c * hw + p];
        float2 y = gr_mul(held[0], *v);
        if (sets > 1) {
            held[1] = m[(coils + c) * hw + p];
            y = gr_add(y, gr_mul(held[1], v[hw]));
        }
        return y;
    }
    __device__ __forceinline__ float2 factor(const float2* m, unsigned i, unsigned c, ULL p) const {
        return m ? m[(i * coils + c) * hw + p] : make_float2(1.f, 0.f);
    }
};
// acc += conj(g z), and conj(z) alone without maps, where g is 1.
__device__ __forceinline__ void gr_back(float2& acc, float2 g, float2 z) {
    acc.x = fmaf(g.x, z.x, fmaf(-g.y, z.y, acc.x));
    acc.y = fmaf(-g.x, z.y, fmaf(-g.y, z.x, acc.y));
}
// The held lines are weighed by f(l, k) and conjugated.
#define GR_WEIGH(f)                                                                              \
    GR_EACH(i, l, k, held) {                                                                     \
        float2 v = a[l * GR_N + k];                                                              \
        float g_ = (f);                                                                          \
        a[l * GR_N + k] = make_float2(v.x * g_, -v.y * g_);                                      \
    }

#define GR_ARGS                                                                                  \
    const float2 *s, const float2 *x, const float *w, const float *kinds, const float2 *tw,      \
        unsigned long long hw, unsigned ks, unsigned ls, unsigned coils, unsigned sets,          \
        unsigned frames, unsigned sitems, unsigned sframes, unsigned witems, unsigned wframes,   \
        unsigned planes
#define GR_SELF {s, x, w, kinds, hw, ks, ls, coils, sets, frames, sitems, sframes, witems, wframes}

// The sums over the coils of each set at this thread's elements of line b, in coil order.
#define GR_CLEAR(acc)                                                                            \
    float2 acc[GR_SETS][GR_SLOTS];                                                               \
    for (unsigned i = 0; i < GR_SETS; ++i)                                                       \
        for (unsigned t = 0; t < GR_SLOTS; ++t) acc[i][t] = make_float2(0.f, 0.f);
#define GR_STORE(acc, out)                                                                       \
    for (unsigned t = 0, k = threadIdx.x; k < GR_N; k += GR_BLOCK, ++t)                          \
        for (unsigned i = 0; i < sets; ++i)                                                      \
            out[((ULL)q * sets + i) * hw + (ULL)k * ks + b * ls] = acc[i][t];

// Adds the `held` coils of the block, conj(factor z) summed over them. For one set each thread
// multiplies its own elements by `one`, their factor, and only the sum crosses the lines; two sets
// need every coil's elements twice.
#define GR_COMBINE(one)                                                                          \
    if (sets == 1) {                                                                             \
        GR_EACH(i, l, k, held) {                                                                 \
            float2 z = make_float2(0.f, 0.f);                                                    \
            gr_back(z, m ? (one) : make_float2(1.f, 0.f), a[l * GR_N + k]);                      \
            a[l * GR_N + k] = z;                                                                 \
        }                                                                                        \
        __syncthreads();                                                                         \
        for (unsigned t = 0, k = threadIdx.x; k < GR_N; k += GR_BLOCK, ++t)                      \
            for (unsigned l = 0; l < held; ++l)                                                  \
                acc[0][t] = gr_add(acc[0][t], a[l * GR_N + k]);                                  \
    } else {                                                                                     \
        for (unsigned t = 0, k = threadIdx.x; k < GR_N; k += GR_BLOCK, ++t)                      \
            for (unsigned l = 0; l < held; ++l)                                                  \
                for (unsigned i = 0; i < sets; ++i)                                              \
                    gr_back(acc[i][t], g.factor(m, i, c0 + l, (ULL)k * ks + b * ls),             \
                            a[l * GR_N + k]);                                                    \
    }

// The whole operator on line blockIdx.x of the image planes whose weights are of `kind`.
extern "C" __global__ void sv_gram_line(GR_ARGS, unsigned kind, float2* out) {
    __shared__ float2 a[GR_ALL];
    const Gram g = GR_SELF;
    const unsigned b = blockIdx.x;
    const float scale = 1.f / GR_N;
    SV_ITEMS(q, planes) {
        ULL at = g.weight(q);
        if ((unsigned)kinds[at] != kind) continue;
        const float2* m = g.maps(q);
        const float* u = w + at * hw;
        GR_CLEAR(acc)
        for (unsigned c0 = 0; c0 < coils; c0 += GR_LINES) {
            unsigned held = min(GR_LINES, coils - c0);
            float2 maps[GR_MINE][GR_SETS];
            GR_EACH(i, l, k, held)
                a[l * GR_N + k] = g.expand(m, q, c0 + l, (ULL)k * ks + b * ls, maps[i]);
            __syncthreads();
            gr_fft(a, tw, held);
            GR_WEIGH(u[(ULL)k * ks] * scale)
            __syncthreads();
            gr_fft(a, tw, held);
            GR_COMBINE(maps[i][0])
            __syncthreads();
        }
        GR_STORE(acc, out)
    }
}

// sv_gram_line with a phase turns[set GR_N + k] on each set's transform: the sets are transformed
// apart, and any number of them is taken.
extern "C" __global__ void sv_gram_turned(GR_ARGS, unsigned kind, const float2* turns, float2* out) {
    __shared__ float2 a[GR_ALL];
    const Gram g = GR_SELF;
    const ULL b = (ULL)blockIdx.x * ls;
    const float scale = 1.f / GR_N;
    SV_ITEMS(q, planes) {
        ULL at = g.weight(q);
        if ((unsigned)kinds[at] != kind) continue;
        const float2* m = g.maps(q);
        const float* u = w + at * hw;
        for (unsigned c0 = 0; c0 < coils; c0 += GR_LINES) {
            unsigned held = min(GR_LINES, coils - c0);
            float2 sum[GR_MINE];
            for (unsigned i = 0; i < GR_MINE; ++i) sum[i] = make_float2(0.f, 0.f);
            for (unsigned s_ = 0; s_ < sets; ++s_) {
                const float2* v = x + ((ULL)q * sets + s_) * hw + b;
                GR_EACH(i, l, k, held)
                    a[l * GR_N + k] = gr_mul(g.factor(m, s_, c0 + l, (ULL)k * ks + b), v[(ULL)k * ks]);
                __syncthreads();
                gr_fft(a, tw, held);
                GR_EACH(i, l, k, held)
                    sum[i] = gr_add(sum[i], gr_mul(a[l * GR_N + k], turns[s_ * GR_N + k]));
                __syncthreads();
            }
            for (unsigned s_ = 0; s_ < sets; ++s_) {
                float2* o = out + ((ULL)q * sets + s_) * hw + b;
                GR_EACH(i, l, k, held) {
                    float g_ = u[(ULL)k * ks] * scale;
                    float2 z = make_float2(sum[i].x * g_, -sum[i].y * g_);
                    a[l * GR_N + k] = gr_mul(z, turns[s_ * GR_N + k]);
                }
                __syncthreads();
                gr_fft(a, tw, held);
                GR_EACH(i, l, k, held) {
                    float2 z = make_float2(0.f, 0.f);
                    gr_back(z, g.factor(m, s_, c0 + l, (ULL)k * ks + b), a[l * GR_N + k]);
                    a[l * GR_N + k] = z;
                }
                __syncthreads();
                for (unsigned k = threadIdx.x; k < GR_N; k += GR_BLOCK) {
                    float2 z = c0 ? o[(ULL)k * ks] : make_float2(0.f, 0.f);
                    for (unsigned l = 0; l < held; ++l) z = gr_add(z, a[l * GR_N + k]);
                    o[(ULL)k * ks] = z;
                }
                __syncthreads();
            }
        }
    }
}

// Coil images whose rows are transformed: rows blockIdx.x GR_LINES .. of coil plane p.
extern "C" __global__ void sv_gram_in(GR_ARGS, unsigned kind, float2* y) {
    __shared__ float2 a[GR_ALL];
    const Gram g = GR_SELF;
    const unsigned h = (unsigned)(hw / GR_N), r = blockIdx.x * GR_LINES;
    if (r >= h) return;
    const unsigned held = min(GR_LINES, h - r);
    SV_ITEMS(p, planes) {
        unsigned q = p / coils, c = p % coils;
        if ((unsigned)kinds[g.weight(q)] != kind) continue;
        const float2* m = g.maps(q);
        float2 maps[GR_SETS];
        GR_EACH(i, l, k, held)
            a[l * GR_N + k] = g.expand(m, q, c, (ULL)(r + l) * GR_N + k, maps);
        __syncthreads();
        gr_fft(a, tw, held);
        GR_EACH(i, l, k, held) y[p * hw + (ULL)(r + l) * GR_N + k] = a[l * GR_N + k];
        __syncthreads();
    }
}

// Their columns, weighed on the way and conjugated.
extern "C" __global__ void sv_gram_mid(GR_ARGS, unsigned kind, float2* y) {
    __shared__ float2 a[GR_ALL];
    const Gram g = GR_SELF;
    const unsigned wide = ks, r = blockIdx.x * GR_LINES;
    if (r >= wide) return;
    const unsigned held = min(GR_LINES, wide - r);
    const float scale = (float)(1.0 / (double)hw);
    SV_ITEMS(p, planes) {
        ULL at = g.weight(p / coils);
        if ((unsigned)kinds[at] != kind) continue;
        float2* z = y + p * hw + r;
        const float* u = w + at * hw + r;
        GR_EACH(i, l, k, held) a[l * GR_N + k] = z[(ULL)k * wide + l];
        __syncthreads();
        gr_fft(a, tw, held);
        GR_WEIGH(u[(ULL)k * wide + l] * scale)
        __syncthreads();
        gr_fft(a, tw, held);
        GR_EACH(i, l, k, held) z[(ULL)k * wide + l] = a[l * GR_N + k];
        __syncthreads();
    }
}

// The way back along row blockIdx.x of every coil image of an image plane, combined.
extern "C" __global__ void sv_gram_out(GR_ARGS, unsigned kind, const float2* y, float2* out) {
    __shared__ float2 a[GR_ALL];
    const Gram g = GR_SELF;
    const unsigned b = blockIdx.x;
    SV_ITEMS(q, planes) {
        if ((unsigned)kinds[g.weight(q)] != kind) continue;
        const float2* m = g.maps(q);
        const float2* z = y + (ULL)q * coils * hw + (ULL)b * GR_N;
        GR_CLEAR(acc)
        for (unsigned c0 = 0; c0 < coils; c0 += GR_LINES) {
            unsigned held = min(GR_LINES, coils - c0);
            GR_EACH(i, l, k, held) a[l * GR_N + k] = z[(c0 + l) * hw + k];
            __syncthreads();
            gr_fft(a, tw, held);
            GR_COMBINE(g.factor(m, 0, c0 + l, (ULL)k * ks + b * ls))
            __syncthreads();
        }
        GR_STORE(acc, out)
    }
}
