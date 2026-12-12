// KSpaceTruncation. Images (P = B*C planes of H x W x D). Resampling goes through planes of
// (P*D, H, W) complex: tr_pack lifts with ifftshift, cuFFT, tr_window cuts the centred window of
// fftshift(F) into (P*D, kh, kw) with ifftshift and the forward ortho scale, cuFFT inverse, and
// tr_unpack writes fftshift(U) * (1/sqrt(kh kw)) * s, the real part for real images.
__device__ __forceinline__ float2 tr_lift(float v) { return make_float2(v, 0.0f); }
__device__ __forceinline__ float2 tr_lift(float2 v) { return v; }
__device__ __forceinline__ double2 tr_lift(double v) { return make_double2(v, 0.0); }
__device__ __forceinline__ double2 tr_lift(double2 v) { return v; }
__device__ __forceinline__ void tr_put(float* o, float2 z) { *o = rt_canon(z.x); }
__device__ __forceinline__ void tr_put(float2* o, float2 z) { *o = rt_canon(z); }
__device__ __forceinline__ void tr_put(double* o, double2 z) { *o = rt_canon(z.x); }
__device__ __forceinline__ void tr_put(double2* o, double2 z) { *o = rt_canon(z); }

template <typename X, typename Z>
__device__ void tr_pack(const X* x, Z* z, unsigned long long planes, unsigned h, unsigned w,
                        unsigned d) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= planes * h * w * d) return;
    unsigned long long j = g % w, i = (g / w) % h, q = g / w / h, dd = q % d, p = q / d;
    unsigned long long si = (i + h / 2) % h, sj = (j + w / 2) % w;
    z[g] = tr_lift(x[((p * h + si) * w + sj) * d + dd]);
}
template <typename Z, typename R>
__device__ void tr_window(const Z* f, Z* u, unsigned long long planes, unsigned h, unsigned w,
                          unsigned kh, unsigned kw, R scale) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= planes * kh * kw) return;
    unsigned long long j = g % kw, i = (g / kw) % kh, q = g / kw / kh;
    unsigned long long r0 = h / 2 - kh / 2, c0 = w / 2 - kw / 2;
    unsigned long long ri = (r0 + (i + kh / 2) % kh + h - h / 2) % h;
    unsigned long long rj = (c0 + (j + kw / 2) % kw + w - w / 2) % w;
    Z v = f[(q * h + ri) * w + rj];
    v.x = v.x * scale;
    v.y = v.y * scale;
    u[g] = v;
}
template <typename Z, typename O, typename R>
__device__ void tr_unpack(const Z* u, O* out, unsigned long long planes, unsigned kh,
                          unsigned kw, unsigned d, R inv, R s) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= planes * kh * kw * d) return;
    unsigned long long dd = g % d, j = (g / d) % kw, i = (g / d / kw) % kh, p = g / d / kw / kh;
    unsigned long long si = (i + kh - kh / 2) % kh, sj = (j + kw - kw / 2) % kw;
    Z v = u[((p * d + dd) * kh + si) * kw + sj];
    v.x = v.x * inv * s;
    v.y = v.y * inv * s;
    tr_put(out + g, v);
}
#define TR(TAG, X, Z, R)                                                                         \
    extern "C" __global__ void tr_pack_##TAG(const X* x, Z* z, unsigned long long planes,         \
                                             unsigned h, unsigned w, unsigned d) {               \
        tr_pack<X, Z>(x, z, planes, h, w, d);                                                    \
    }                                                                                            \
    extern "C" __global__ void tr_unpack_##TAG(const Z* u, X* out, unsigned long long planes,     \
                                               unsigned kh, unsigned kw, unsigned d, R inv,      \
                                               R s) {                                            \
        tr_unpack<Z, X, R>(u, out, planes, kh, kw, d, inv, s);                                   \
    }
TR(f4, float, float2, float)
TR(c8, float2, float2, float)
TR(f8, double, double2, double)
TR(c16, double2, double2, double)
extern "C" __global__ void tr_window_c8(const float2* f, float2* u, unsigned long long planes,
                                        unsigned h, unsigned w, unsigned kh, unsigned kw,
                                        float scale) {
    tr_window<float2, float>(f, u, planes, h, w, kh, kw, scale);
}
extern "C" __global__ void tr_window_c16(const double2* f, double2* u, unsigned long long planes,
                                         unsigned h, unsigned w, unsigned kh, unsigned kw,
                                         double scale) {
    tr_window<double2, double>(f, u, planes, h, w, kh, kw, scale);
}
// The centred (kh, kw) window of every plane, any element type (by its byte width).
template <typename E>
__device__ void tr_cut(const E* x, E* out, unsigned long long planes, unsigned h, unsigned w,
                       unsigned d, unsigned kh, unsigned kw) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= planes * kh * kw * d) return;
    unsigned long long dd = g % d, j = (g / d) % kw, i = (g / d / kw) % kh, p = g / d / kw / kh;
    out[g] = x[((p * h + h / 2 - kh / 2 + i) * w + w / 2 - kw / 2 + j) * d + dd];
}
#define TRC(N, E)                                                                                \
    extern "C" __global__ void tr_cut##N(const E* x, E* out, unsigned long long planes,          \
                                         unsigned h, unsigned w, unsigned d, unsigned kh,         \
                                         unsigned kw) {                                           \
        tr_cut<E>(x, out, planes, h, w, d, kh, kw);                                              \
    }
TRC(1, unsigned char)
TRC(2, unsigned short)
TRC(4, unsigned int)
TRC(8, unsigned long long)
TRC(16, ulonglong2)
// Each affine's first two columns (rows 0..2) scaled by H / kh and W / kw, the host's order.
extern "C" __global__ void tr_affine(const double* a, double* o, unsigned b, double fh, double fw) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * 16) return;
    unsigned r = (i / 4) % 4, c = i % 4;
    double v = a[i];
    o[i] = r < 3 && c == 0 ? v * fh : r < 3 && c == 1 ? v * fw : v;
}
// native_matrix (B, 2) int64 and voxel_spacing_mm (B, 2) float32.
extern "C" __global__ void tr_matrix(long long* m, unsigned b, long long h, long long w) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b) { m[2 * i] = h; m[2 * i + 1] = w; }
}
template <typename S>
__device__ void tr_spacing(const S* v, unsigned n, float* out, unsigned b, float sh, float sw) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    out[2 * i] = (float)v[i * n] * sh;
    out[2 * i + 1] = (float)v[i * n + n - 1] * sw;
}
#define TRS(TAG, S)                                                                              \
    extern "C" __global__ void tr_spacing_##TAG(const S* v, unsigned n, float* out, unsigned b,   \
                                                float sh, float sw) {                            \
        tr_spacing<S>(v, n, out, b, sh, sw);                                                     \
    }
TRS(f4, float)
TRS(f8, double)
TRS(i4, int)
TRS(i8, long long)
