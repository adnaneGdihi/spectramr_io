// RetrospectiveImageUndersampling. The image is lifted to (P*D, H, W) complex planes with
// ifftshift by truncation.cu's tr_pack; cuFFT forward gives F = fft(ifftshift(x)). us_mask keeps
// F[k] times the forward ortho scale where the centred mask at fftshift(k) is set and writes an
// exact zero elsewhere (the host zeroes, so a NaN there is dropped too); cuFFT inverse; us_mag
// writes |fftshift(G) / sqrt(H W)| back to (P, H, W, D) through the hypot owners.
__device__ __forceinline__ float us_abs(float2 z) { return hypot_cr(z.x, z.y); }
__device__ __forceinline__ double us_abs(double2 z) { return hypot64_cr(z.x, z.y); }

template <typename Z, typename R>
__device__ void us_mask(Z* f, const unsigned char* mask, unsigned long long n, unsigned h,
                        unsigned w, R scale) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n * h * w) return;
    unsigned long long j = g % w, i = (g / w) % h;
    unsigned long long ci = (i + h / 2) % h, cj = (j + w / 2) % w;
    Z v = f[g];
    if (mask[ci * w + cj] == 0) {
        v.x = 0;
        v.y = 0;
    } else {
        v.x = v.x * scale;
        v.y = v.y * scale;
    }
    f[g] = v;
}
template <typename Z, typename R>
__device__ void us_mag(const Z* u, R* out, unsigned long long planes, unsigned h, unsigned w,
                       unsigned d, R inv) {
    unsigned long long g = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= planes * h * w * d) return;
    unsigned long long dd = g % d, j = (g / d) % w, i = (g / d / w) % h, p = g / d / w / h;
    unsigned long long si = (i + h - h / 2) % h, sj = (j + w - w / 2) % w;
    Z v = u[((p * d + dd) * h + si) * w + sj];
    v.x = v.x * inv;
    v.y = v.y * inv;
    out[g] = rt_canon(us_abs(v));
}
#define USK(TAG, Z, R)                                                                           \
    extern "C" __global__ void us_mask_##TAG(Z* f, const unsigned char* mask,                     \
                                             unsigned long long n, unsigned h, unsigned w,        \
                                             R scale) {                                           \
        us_mask<Z, R>(f, mask, n, h, w, scale);                                                  \
    }                                                                                            \
    extern "C" __global__ void us_mag_##TAG(const Z* u, R* out, unsigned long long planes,        \
                                            unsigned h, unsigned w, unsigned d, R inv) {          \
        us_mag<Z, R>(u, out, planes, h, w, d, inv);                                              \
    }
USK(c8, float2, float)
USK(c16, double2, double)
