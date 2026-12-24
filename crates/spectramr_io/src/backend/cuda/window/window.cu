// Sliding-window gather and overlap-add on torch's stream (kernels/window is the host twin).
// Every float operation is an explicit-rounding intrinsic, so NVRTC's default --fmad=true cannot
// contract a product into a sum: each voxel's arithmetic is the host's and the owner's, in the
// windows' visiting order, one thread per output element and no atomics.

typedef unsigned int U;
typedef unsigned long long ULL;

struct Geo {
    U n[3], p[3], s[3], k[3];
};

#define GEO_ARGS U n0, U n1, U n2, U p0, U p1, U p2, U s0, U s1, U s2, U k0, U k1, U k2
#define GEO {{n0, n1, n2}, {p0, p1, p2}, {s0, s1, s2}, {k0, k1, k2}}
#define GRID_LOOP(o, total) \
    for (ULL o = blockIdx.x * (ULL)blockDim.x + threadIdx.x; o < (total); \
         o += (ULL)gridDim.x * blockDim.x)

// The owner's F.pad source of padded position j (end pads only): mirror without repeating the
// edge (period 2(n-1), a size-1 axis replicated) or replicate.
__device__ __forceinline__ U sw_src(U j, U n, U reflect) {
    if (j < n) return j;
    if (!reflect || n == 1u) return n - 1u;
    U per = 2u * (n - 1u), r = j % per;
    return r >= n ? per - r : r;
}

template <typename T>
__device__ void sw_extract(const T* __restrict__ x, T* __restrict__ out, Geo g, U reflect, U B,
                           U C, U first, ULL total) {
    ULL plane = (ULL)g.n[1] * g.n[2];
    GRID_LOOP(o, total) {
        ULL t = o;
        U rx = t % g.p[2]; t /= g.p[2];
        U ry = t % g.p[1]; t /= g.p[1];
        U rz = t % g.p[0]; t /= g.p[0];
        U c = t % C; t /= C;
        U b = t % B; t /= B;
        ULL l = first + t;
        U kx = l % g.k[2], ky = (l / g.k[2]) % g.k[1], kz = l / ((ULL)g.k[2] * g.k[1]);
        U z = sw_src(kz * g.s[0] + rz, g.n[0], reflect);
        U y = sw_src(ky * g.s[1] + ry, g.n[1], reflect);
        U xx = sw_src(kx * g.s[2] + rx, g.n[2], reflect);
        out[o] = x[((ULL)b * C + c) * g.n[0] * plane + z * plane + (ULL)y * g.n[2] + xx];
    }
}

#define EXTRACT(name, T)                                                                       \
    extern "C" __global__ void name(const T* x, T* out, GEO_ARGS, U reflect, U B, U C, U first, \
                                    ULL total) {                                                \
        Geo g = GEO;                                                                            \
        sw_extract<T>(x, out, g, reflect, B, C, first, total);                                  \
    }
EXTRACT(sw_extract_1, unsigned char)
EXTRACT(sw_extract_2, unsigned short)
EXTRACT(sw_extract_4, unsigned int)
EXTRACT(sw_extract_8, ULL)
EXTRACT(sw_extract_16, ulonglong2)

// One axis of the owner's Gaussian as torch's CUDA kernels compute it: (r - half), squared,
// negated, times the host-rounded reciprocal of the divisor, then expf.
__device__ __forceinline__ float sw_g(U r, float half, float inv) {
    float c = __fsub_rn((float)r, half);
    return exp_f32(__fmul_rn(-__fmul_rn(c, c), inv));
}

extern "C" __global__ void sw_weight(float* out, U p0, U p1, U p2, float i0, float i1, float i2,
                                     float h0, float h1, float h2, U gaussian) {
    GRID_LOOP(o, (ULL)p0 * p1 * p2) {
        if (!gaussian) {
            out[o] = 1.0f;
            continue;
        }
        U rx = o % p2, ry = (o / p2) % p1, rz = o / ((ULL)p2 * p1);
        out[o] = __fmul_rn(__fmul_rn(sw_g(rz, h0, i0), sw_g(ry, h1, i1)), sw_g(rx, h2, i2));
    }
}

// acc + p * w in the accumulator's dtype (torch promotes the weight to the prediction's dtype,
// a complex prediction times w + 0i as c10::complex multiplies).
__device__ __forceinline__ float sw_bl(float a, float p, float w) {
    return __fadd_rn(a, __fmul_rn(p, w));
}
__device__ __forceinline__ double sw_bl(double a, double p, float w) {
    return __dadd_rn(a, __dmul_rn(p, (double)w));
}
__device__ __forceinline__ float sw_bl(float a, double p, float w) {
    return __double2float_rn(__dadd_rn((double)a, __dmul_rn(p, (double)w)));
}
__device__ __forceinline__ float2 sw_bl(float2 a, float2 p, float w) {
    float re = __fsub_rn(__fmul_rn(p.x, w), __fmul_rn(p.y, 0.0f));
    float im = __fadd_rn(__fmul_rn(p.x, 0.0f), __fmul_rn(p.y, w));
    return make_float2(__fadd_rn(a.x, re), __fadd_rn(a.y, im));
}
__device__ __forceinline__ double2 sw_bl(double2 a, double2 p, float w) {
    double wd = (double)w;
    double re = __dsub_rn(__dmul_rn(p.x, wd), __dmul_rn(p.y, 0.0));
    double im = __dadd_rn(__dmul_rn(p.x, 0.0), __dmul_rn(p.y, wd));
    return make_double2(__dadd_rn(a.x, re), __dadd_rn(a.y, im));
}

// float16 as its bits: PTX cvt widens exactly and narrows to nearest even (torch's __float2half).
#ifdef __HIP__
__device__ __forceinline__ float sw_h2f(unsigned short h) {
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return (float)v;
}
__device__ __forceinline__ unsigned short sw_f2h(float f) {
    _Float16 v = (_Float16)f;
    unsigned short h;
    __builtin_memcpy(&h, &v, 2);
    return h;
}
#else
__device__ __forceinline__ float sw_h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short sw_f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
#endif
// The 3-D owner's float16 buffer: a float32 product, a float32 add, the sum rounded to float16.
__device__ __forceinline__ unsigned short sw_bl(unsigned short a, unsigned short p, float w) {
    return sw_f2h(__fadd_rn(sw_h2f(a), __fmul_rn(sw_h2f(p), w)));
}
// The 2-D owner's float32 buffer taking a float16 prediction.
__device__ __forceinline__ float sw_bl(float a, unsigned short p, float w) {
    return __fadd_rn(a, __fmul_rn(sw_h2f(p), w));
}

// acc / max(count, 1e-8), the count promoted; complex as c10::complex divides by c + 0i.
__device__ __forceinline__ float sw_nm(float a, float c) { return __fdiv_rn(a, c); }
__device__ __forceinline__ double sw_nm(double a, float c) { return __ddiv_rn(a, (double)c); }
__device__ __forceinline__ float2 sw_nm(float2 a, float c) {
    float d = 0.0f, rat = __fdiv_rn(d, c);
    float scl = __fdiv_rn(1.0f, __fadd_rn(c, __fmul_rn(d, rat)));
    return make_float2(__fmul_rn(__fadd_rn(a.x, __fmul_rn(a.y, rat)), scl),
                       __fmul_rn(__fsub_rn(a.y, __fmul_rn(a.x, rat)), scl));
}
__device__ __forceinline__ double2 sw_nm(double2 a, float c) {
    double cd = (double)c, d = 0.0, rat = __ddiv_rn(d, cd);
    double scl = __ddiv_rn(1.0, __dadd_rn(cd, __dmul_rn(d, rat)));
    return make_double2(__dmul_rn(__dadd_rn(a.x, __dmul_rn(a.y, rat)), scl),
                        __dmul_rn(__dsub_rn(a.y, __dmul_rn(a.x, rat)), scl));
}

// The windows along axis a covering position z: k * s <= z < k * s + p.
__device__ __forceinline__ void sw_cover(const Geo& g, int a, U z, U* lo, U* hi) {
    U p = g.p[a], s = g.s[a];
    *lo = z + 1u > p ? (z + 1u - p + s - 1u) / s : 0u;
    U h = z / s + 1u;
    *hi = h < g.k[a] ? h : g.k[a];
}

// Each thread owns one voxel of the chunk's bounding box and adds the chunk's covering windows
// in visiting order.
template <typename A, typename P>
__device__ void sw_acc(A* acc, const P* __restrict__ pred, const float* __restrict__ w, Geo g,
                       U B, U C, U first, U count, U lo0, U lo1, U lo2, U e0, U e1, U e2) {
    ULL vox = (ULL)g.p[0] * g.p[1] * g.p[2];
    ULL end = (ULL)first + count;
    GRID_LOOP(o, (ULL)B * C * e0 * e1 * e2) {
        ULL t = o;
        U x = lo2 + t % e2; t /= e2;
        U y = lo1 + t % e1; t /= e1;
        U z = lo0 + t % e0; t /= e0;
        U c = t % C, b = t / C;
        ULL ai = (((ULL)b * C + c) * g.n[0] + z) * g.n[1] * g.n[2] + (ULL)y * g.n[2] + x;
        A a = acc[ai];
        U zl, zh, yl, yh, xl, xh;
        sw_cover(g, 0, z, &zl, &zh);
        sw_cover(g, 1, y, &yl, &yh);
        sw_cover(g, 2, x, &xl, &xh);
        for (U kz = zl; kz < zh; ++kz)
            for (U ky = yl; ky < yh; ++ky)
                for (U kx = xl; kx < xh; ++kx) {
                    ULL l = ((ULL)kz * g.k[1] + ky) * g.k[2] + kx;
                    if (l < first || l >= end) continue;
                    U wi = ((z - kz * g.s[0]) * g.p[1] + (y - ky * g.s[1])) * g.p[2] +
                           (x - kx * g.s[2]);
                    a = sw_bl(a, pred[(((l - first) * B + b) * C + c) * vox + wi], w[wi]);
                }
        acc[ai] = a;
    }
}

#define ACC(name, A, P)                                                                     \
    extern "C" __global__ void name(A* acc, const P* pred, const float* w, GEO_ARGS, U B, U C, \
                                    U first, U count, U lo0, U lo1, U lo2, U e0, U e1, U e2) {   \
        Geo g = GEO;                                                                         \
        sw_acc<A, P>(acc, pred, w, g, B, C, first, count, lo0, lo1, lo2, e0, e1, e2);         \
    }
ACC(sw_acc_f32_f32, float, float)
ACC(sw_acc_f64_f64, double, double)
ACC(sw_acc_f32_f64, float, double)
ACC(sw_acc_c64_c64, float2, float2)
ACC(sw_acc_c128_c128, double2, double2)
ACC(sw_acc_f16_f16, unsigned short, unsigned short)
ACC(sw_acc_f32_f16, float, unsigned short)

// acc /= max(count, 1e-8) in place; each thread sums its voxel's weights over every covering
// window in visiting order, as the host's count plane does.
template <typename A>
__device__ void sw_fin(A* acc, const float* __restrict__ w, Geo g, ULL planes) {
    ULL vox = (ULL)g.n[0] * g.n[1] * g.n[2];
    GRID_LOOP(o, planes * vox) {
        ULL v = o % vox;
        U x = v % g.n[2], y = (v / g.n[2]) % g.n[1], z = v / ((ULL)g.n[2] * g.n[1]);
        U zl, zh, yl, yh, xl, xh;
        sw_cover(g, 0, z, &zl, &zh);
        sw_cover(g, 1, y, &yl, &yh);
        sw_cover(g, 2, x, &xl, &xh);
        float cnt = 0.0f;
        for (U kz = zl; kz < zh; ++kz)
            for (U ky = yl; ky < yh; ++ky)
                for (U kx = xl; kx < xh; ++kx)
                    cnt = __fadd_rn(cnt, w[((z - kz * g.s[0]) * g.p[1] + (y - ky * g.s[1])) *
                                               g.p[2] + (x - kx * g.s[2])]);
        acc[o] = sw_nm(acc[o], cnt < 1e-8f ? 1e-8f : cnt);
    }
}

#define FIN(name, A)                                                         \
    extern "C" __global__ void name(A* acc, const float* w, GEO_ARGS, ULL planes) { \
        Geo g = GEO;                                                         \
        sw_fin<A>(acc, w, g, planes);                                        \
    }
FIN(sw_fin_f32, float)
FIN(sw_fin_f64, double)
FIN(sw_fin_c64, float2)
FIN(sw_fin_c128, double2)
