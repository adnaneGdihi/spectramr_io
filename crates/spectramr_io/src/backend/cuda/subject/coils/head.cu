// CoilCombineTransform, head mount (transforms/project/coil_head*.rs): a key's coil data as a
// pipeline of steps over planes laid out (B, C, D, H, W) in the compute precision T: load (and
// join interleaved pairs), centred FFTs as shift -> cuFFT -> shift and scale, the grouped coil
// RSS (|z| squared, groups of 16 coils added in order), per-coil magnitude, the slice pairing back
// to k-space, the divisors, and the emit to (B, C, H, W, D) in the held dtype X.

template <typename T> struct HdC;
template <> struct HdC<float> { typedef float2 t; };
template <> struct HdC<double> { typedef double2 t; };

template <typename T> __device__ __forceinline__ T hd_abs(T re, T im);
template <> __device__ __forceinline__ float hd_abs<float>(float re, float im) { return hypot_cr(re, im); }
template <> __device__ __forceinline__ double hd_abs<double>(double re, double im) { return hypot64_cr(re, im); }

// Natural plane index of (item, c, d, y, x) in (B, C, D, H, W) and source index in (B, C', H, W, D).
#define HD_SPLIT(t, C, D, H, W)                                                      \
    unsigned x = (unsigned)((t) % (W)), y = (unsigned)(((t) / (W)) % (H));          \
    u64 r_ = (t) / ((u64)(H) * (W));                                                 \
    unsigned d = (unsigned)(r_ % (D)), ch = (unsigned)((r_ / (D)) % (C));            \
    u64 item = r_ / (D) / (C)

// kind 0 c8, 1 c16, 2 pairs f4, 3 pairs f8 -> complex T; 4 f4, 5 f8 -> real T (into re only).
template <typename T>
__device__ void hd_load(const void* src, unsigned kind, T* z, unsigned b, unsigned C, unsigned H,
                        unsigned W, unsigned D) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, n = (u64)b * C * D * H * W;
    if (t >= n) return;
    HD_SPLIT(t, C, D, H, W);
    u64 hwd = (u64)H * W * D, at = ((u64)y * W + x) * D + d;
    if (kind >= 4) {
        u64 e = (item * C + ch) * hwd + at;
        z[t] = kind == 4 ? (T)((const float*)src)[e] : (T)((const double*)src)[e];
        return;
    }
    T re, im;
    if (kind >= 2) {
        u64 e = (item * C + ch) * 2 * hwd + at;
        re = kind == 2 ? (T)((const float*)src)[e] : (T)((const double*)src)[e];
        im = kind == 2 ? (T)((const float*)src)[e + hwd] : (T)((const double*)src)[e + hwd];
    } else {
        u64 e = ((item * C + ch) * hwd + at) * 2;
        re = kind == 0 ? (T)((const float*)src)[e] : (T)((const double*)src)[e];
        im = kind == 0 ? (T)((const float*)src)[e + 1] : (T)((const double*)src)[e + 1];
    }
    z[2 * t] = re;
    z[2 * t + 1] = im;
}

// y = ifftshift(z) per (H, W) plane (in); z = fftshift(y) * s (out). n planes of H x W complex.
template <typename T>
__device__ void hd_shift(const T* a, T* o, u64 planes, unsigned H, unsigned W, unsigned out, T s) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, hw = (u64)H * W;
    if (t >= planes * hw) return;
    unsigned x = (unsigned)(t % W), y = (unsigned)((t / W) % H);
    u64 p = t / hw;
    unsigned sy = out ? (y + H - H / 2) % H : (y + H / 2) % H;
    unsigned sx = out ? (x + W - W / 2) % W : (x + W / 2) % W;
    u64 e = p * hw + (u64)sy * W + sx;
    T re = a[2 * e], im = a[2 * e + 1];
    o[2 * t] = out ? rt_canon(re * s) : re;
    o[2 * t + 1] = out ? rt_canon(im * s) : im;
}

// r[item, g, d, y, x] = sqrt(sum |z|^2) over the group's coils: contiguous groups of C / G coils,
// or (strided) the coils g, g + G, g + 2G, .. (a [coils, groups] layout read as coils-major).
template <typename T>
__device__ void hd_rss(const T* z, unsigned cplx, T* r, unsigned b, unsigned C, unsigned G,
                       unsigned strided, u64 plane) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * G * plane) return;
    u64 q = t % plane, rg = t / plane;
    unsigned g = (unsigned)(rg % G);
    u64 item = rg / G;
    unsigned per = C / G;
    T acc = 0;
    for (unsigned g0 = 0; g0 < per; g0 += 16) {
        T part = 0;
        for (unsigned k = g0; k < min(g0 + 16, per); ++k) {
            unsigned ch = strided ? k * G + g : g * per + k;
            u64 e = (item * C + ch) * plane + q;
            T m = cplx ? hd_abs<T>(z[2 * e], z[2 * e + 1]) : (T)fabs((double)z[e]);
            part = part + m * m;
        }
        acc = g0 == 0 ? part : acc + part;
    }
    r[t] = rt_canon(sqrt(acc));
}

template <typename T>
__device__ void hd_mag(const T* z, T* r, u64 n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) r[t] = rt_canon(hd_abs<T>(z[2 * t], z[2 * t + 1]));
}

// r (B, 1, D, H, W) real to z (B, 1, Do, H, W): adjacent slices as (re, im) or (r, 0).
template <typename T>
__device__ void hd_join(const T* r, T* z, unsigned b, unsigned D, unsigned Do, u64 hw) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * Do * hw) return;
    u64 q = t % hw, rd = t / hw;
    unsigned d = (unsigned)(rd % Do);
    u64 item = rd / Do;
    if (Do != D) {
        z[2 * t] = r[(item * D + 2 * d) * hw + q];
        z[2 * t + 1] = r[(item * D + 2 * d + 1) * hw + q];
    } else {
        z[2 * t] = r[t];
        z[2 * t + 1] = 0;
    }
}

// r /= T(by[item, j]) for each of the n divisors in order.
template <typename T>
__device__ void hd_div(T* r, const double* by, unsigned n, u64 per) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 item = t / per;
    T v = r[t];
    for (unsigned j = 0; j < n; ++j) v = v / (T)by[item * n + j];
    r[t] = rt_canon(v);
}

// T to the held X: a plain cast, or float16 bits as the host rounds them (via float32 from double).
template <typename X, typename T> __device__ __forceinline__ X hd_cvt(T v) { return (X)v; }
template <> __device__ __forceinline__ unsigned short hd_cvt<unsigned short, float>(float v) { return f2h(v); }
template <> __device__ __forceinline__ unsigned short hd_cvt<unsigned short, double>(double v) { return d2h_torch(v); }

// Emit from (B, C, D, H, W) planes to (B, C', H, W, D): mode 0 complex T, 1 stacked [Re c, Im c]
// held to X, 2 real held to X.
template <typename T, typename X>
__device__ void hd_emit(const T* z, X* out, unsigned mode, unsigned b, unsigned C, unsigned H,
                        unsigned W, unsigned D) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, n = (u64)b * C * D * H * W;
    if (t >= n) return;
    HD_SPLIT(t, C, D, H, W);
    u64 hwd = (u64)H * W * D, at = ((u64)y * W + x) * D + d;
    if (mode == 2) {
        out[(item * C + ch) * hwd + at] = hd_cvt<X>(z[t]);
    } else if (mode == 1) {
        u64 e = (item * C + ch) * 2 * hwd + at;
        out[e] = hd_cvt<X>(z[2 * t]);
        out[e + hwd] = hd_cvt<X>(z[2 * t + 1]);
    } else {
        u64 e = ((item * C + ch) * hwd + at) * 2;
        out[e] = hd_cvt<X>(z[2 * t]);
        out[e + 1] = hd_cvt<X>(z[2 * t + 1]);
    }
}

#define HD_T(TAG, T)                                                                              \
    extern "C" __global__ void hd_load_##TAG(const void* s, unsigned k, T* z, unsigned b,       \
                                             unsigned C, unsigned H, unsigned W, unsigned D) {   \
        hd_load<T>(s, k, z, b, C, H, W, D);                                                      \
    }                                                                                            \
    extern "C" __global__ void hd_shift_##TAG(const T* a, T* o, u64 p, unsigned H, unsigned W,  \
                                              unsigned out, double s) {                           \
        hd_shift<T>(a, o, p, H, W, out, (T)s);                                                    \
    }                                                                                            \
    extern "C" __global__ void hd_rss_##TAG(const T* z, unsigned c, T* r, unsigned b,           \
                                            unsigned C, unsigned G, unsigned st, u64 plane) {     \
        hd_rss<T>(z, c, r, b, C, G, st, plane);                                                   \
    }                                                                                            \
    extern "C" __global__ void hd_mag_##TAG(const T* z, T* r, u64 n) { hd_mag<T>(z, r, n); }   \
    extern "C" __global__ void hd_join_##TAG(const T* r, T* z, unsigned b, unsigned D,          \
                                             unsigned Do, u64 hw) {                               \
        hd_join<T>(r, z, b, D, Do, hw);                                                           \
    }                                                                                            \
    extern "C" __global__ void hd_div_##TAG(T* r, const double* by, unsigned n, u64 per,        \
                                            u64 total) {                                          \
        if ((u64)blockIdx.x * blockDim.x + threadIdx.x < total) hd_div<T>(r, by, n, per);         \
    }                                                                                            \
    extern "C" __global__ void hd_emit_##TAG##_f4(const T* z, float* o, unsigned m, unsigned b,  \
                                                  unsigned C, unsigned H, unsigned W,            \
                                                  unsigned D) {                                  \
        hd_emit<T, float>(z, o, m, b, C, H, W, D);                                                \
    }                                                                                            \
    extern "C" __global__ void hd_emit_##TAG##_f8(const T* z, double* o, unsigned m, unsigned b, \
                                                  unsigned C, unsigned H, unsigned W,            \
                                                  unsigned D) {                                  \
        hd_emit<T, double>(z, o, m, b, C, H, W, D);                                               \
    }                                                                                            \
    extern "C" __global__ void hd_emit_##TAG##_h2(const T* z, unsigned short* o, unsigned m,     \
                                                  unsigned b, unsigned C, unsigned H,            \
                                                  unsigned W, unsigned D) {                      \
        hd_emit<T, unsigned short>(z, o, m, b, C, H, W, D);                                       \
    }
HD_T(f4, float)
HD_T(f8, double)
