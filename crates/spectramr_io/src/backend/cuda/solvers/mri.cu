// The per-plane kernels of the solver space: `blockIdx.y` strides over the planes, x over one
// plane's elements. Coil data is (items, frames, C, H, W); maps and weights are shared over items
// and frames as `solvers/space.rs::Lead::at` says.

#define SV_PLANES(p, planes) SV_ITEMS(p, planes)

// dst[i, j] = src[(i + sh) % h, (j + sw) % w] s: a centring shift and the DFT's scale.
extern "C" __global__ void sv_shift(const float2* src, float2* dst, unsigned h, unsigned w,
                                    unsigned sh, unsigned sw, float s, unsigned planes) {
    ULL e = SV_E, hw = (ULL)h * w;
    if (e >= hw) return;
    unsigned i = (unsigned)e / w, j = (unsigned)e % w;
    ULL from = (ULL)((i + sh) % h) * w + (j + sw) % w;
    SV_PLANES(p, planes) {
        float2 v = src[p * hw + from];
        dst[p * hw + e] = make_float2(v.x * s, v.y * s);
    }
}

// Weights moved to the DFT's order, squared when `square`.
extern "C" __global__ void sv_order(const float* src, float* dst, unsigned h, unsigned w,
                                    unsigned square, unsigned planes) {
    ULL e = SV_E, hw = (ULL)h * w;
    if (e >= hw) return;
    unsigned i = (unsigned)e / w, j = (unsigned)e % w;
    ULL from = (ULL)((i + h / 2) % h) * w + (j + w / 2) % w;
    SV_PLANES(p, planes) {
        float v = src[p * hw + from];
        dst[p * hw + e] = square ? v * v : v;
    }
}

// y *= w s on every coil plane.
extern "C" __global__ void sv_weigh(float2* y, const float* w, float s, unsigned long long hw,
                                    unsigned coils, unsigned frames, unsigned litems,
                                    unsigned lframes, unsigned planes) {
    ULL e = SV_E;
    if (e >= hw) return;
    SV_PLANES(p, planes) {
        float g = w[sv_lead(p / coils, frames, litems, lframes) * hw + e] * s;
        float2 v = y[p * hw + e];
        y[p * hw + e] = make_float2(v.x * g, v.y * g);
    }
}

// y_c = sum_m S_{m,c} x_m, sets in order from 0.
extern "C" __global__ void sv_expand(const float2* s, const float2* x, float2* y,
                                     unsigned long long hw, unsigned coils, unsigned sets,
                                     unsigned frames, unsigned litems, unsigned lframes,
                                     unsigned planes) {
    ULL e = SV_E;
    if (e >= hw) return;
    SV_PLANES(p, planes) {
        unsigned q = p / coils, c = p % coils;
        ULL at = sv_lead(q, frames, litems, lframes) * sets;
        float re = 0.f, im = 0.f;
        for (unsigned m = 0; m < sets; ++m) {
            float2 a = s[((at + m) * coils + c) * hw + e], v = x[((ULL)q * sets + m) * hw + e];
            re = re + (a.x * v.x - a.y * v.y);
            im = im + (a.x * v.y + a.y * v.x);
        }
        y[p * hw + e] = make_float2(re, im);
    }
}

// x_m = sum_c conj(S_{m,c}) y_c, coils in order from 0.
extern "C" __global__ void sv_combine(const float2* s, const float2* y, float2* x,
                                      unsigned long long hw, unsigned coils, unsigned sets,
                                      unsigned frames, unsigned litems, unsigned lframes,
                                      unsigned planes) {
    ULL e = SV_E;
    if (e >= hw) return;
    SV_PLANES(p, planes) {
        unsigned q = p / sets, m = p % sets;
        ULL at = (sv_lead(q, frames, litems, lframes) * sets + m) * coils;
        float re = 0.f, im = 0.f;
        for (unsigned c = 0; c < coils; ++c) {
            float2 a = s[(at + c) * hw + e], v = y[((ULL)q * coils + c) * hw + e];
            re = re + (a.x * v.x + a.y * v.y);
            im = im + (a.x * v.y - a.y * v.x);
        }
        x[p * hw + e] = make_float2(re, im);
    }
}

// One wavelet level along the rows' axis (`down`) or the columns' of the rows x cols block of
// every plane (row stride w), src to dst: kernels/wavelet.rs's sums in its order. f holds the T
// low taps, then the T high ones.
template <int TAPS>
__device__ __forceinline__ void sv_dwt_body(const float2* src, float2* dst, const float* f,
                                            unsigned taps, ULL hw, unsigned w, unsigned rows,
                                            unsigned cols, unsigned down, unsigned inverse,
                                            unsigned planes) {
    ULL e = SV_E;
    if (e >= (ULL)rows * cols) return;
    int T = TAPS ? TAPS : (int)taps;
    unsigned i = (unsigned)e / cols, j = (unsigned)e % cols;
    int n = down ? rows : cols, half = n / 2, o = down ? i : j;
    unsigned fixed = down ? j : i * w, step = down ? w : 1;
    SV_PLANES(p, planes) {
        const float2* z = src + p * hw + fixed;
        float re = 0.f, im = 0.f;
        if (inverse) {
            int u = o + T / 2 - 1, t0 = u % 2, k0 = u / 2 % half;
#pragma unroll
            for (int s = 0; s < T / 2; ++s) {
                int t = t0 + 2 * s, k = k0 - s;
                while (k < 0) k += half;
                float2 a = z[(ULL)k * step], b = z[(ULL)(half + k) * step];
                re = re + a.x * f[t];
                im = im + a.y * f[t];
                re = re + b.x * f[T + t];
                im = im + b.y * f[T + t];
            }
        } else {
            int k = o < half ? o : o - half;
            const float* g = o < half ? f : f + T;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int at = 2 * k + t + 1 - T / 2;
                while (at < 0) at += n;
                while (at >= n) at -= n;
                float2 a = z[(ULL)at * step];
                re = re + a.x * g[t];
                im = im + a.y * g[t];
            }
        }
        dst[p * hw + (ULL)i * w + j] = make_float2(re, im);
    }
}
#define SV_DWT(NAME, TAPS)                                                                       \
    extern "C" __global__ void NAME(const float2* src, float2* dst, const float* f,              \
                                    unsigned taps, unsigned long long hw, unsigned w,            \
                                    unsigned rows, unsigned cols, unsigned down,                 \
                                    unsigned inverse, unsigned planes) {                         \
        sv_dwt_body<TAPS>(src, dst, f, taps, hw, w, rows, cols, down, inverse, planes);          \
    }
SV_DWT(sv_dwt2, 2)
SV_DWT(sv_dwt8, 8)
SV_DWT(sv_dwt, 0)

// differs[2 p] = 1 when the rows of weight plane p are not all alike, differs[2 p + 1] its columns.
extern "C" __global__ void sv_gram_kind(const float* w, float* differs, unsigned h, unsigned wide,
                                        unsigned planes) {
    ULL e = SV_E, hw = (ULL)h * wide;
    if (e >= hw) return;
    unsigned i = (unsigned)e / wide, j = (unsigned)e % wide;
    SV_ITEMS(p, planes) {
        const float* v = w + p * hw;
        if (v[e] != v[j]) differs[2 * p] = 1.f;
        if (v[e] != v[(ULL)i * wide]) differs[2 * p + 1] = 1.f;
    }
}
