// PhysicsSynchronization / ScoutAcquisitionTransform (transforms/device/fft_heads.rs). Images are
// (planes, H, W, D); the transforms run on contiguous (planes D, H, W) grids. fh_pack lifts a
// source value to complex at its ifftshift position; fh_stack / fh_unpack read the transform back
// at its fftshift position, times the orthonormal scale; fh_window keeps the centred window of an
// unshifted spectrum (times the scale) and zeroes the rest; fh_cut is the k-space window copy.
template <typename Z> struct fh_r;
template <> struct fh_r<float2> { typedef float T; };
template <> struct fh_r<double2> { typedef double T; };

template <typename Z, typename S> __device__ __forceinline__ Z fh_lift(const S* x, unsigned long long i);
#define FH_REAL(Z, S, CAST)                                                                      \
    template <> __device__ __forceinline__ Z fh_lift<Z, S>(const S* x, unsigned long long i) {  \
        Z z;                                                                                     \
        z.x = CAST(x[i]);                                                                        \
        z.y = 0;                                                                                 \
        return z;                                                                                \
    }
FH_REAL(float2, float, (float))
FH_REAL(double2, double, (double))
FH_REAL(float2, unsigned char, (float))
FH_REAL(float2, short, (float))
FH_REAL(float2, unsigned short, (float))
FH_REAL(float2, int, __int2float_rn)
template <> __device__ __forceinline__ float2 fh_lift<float2, float2>(const float2* x, unsigned long long i) { return x[i]; }
template <> __device__ __forceinline__ double2 fh_lift<double2, double2>(const double2* x, unsigned long long i) { return x[i]; }

__device__ __forceinline__ void fh_at(unsigned long long e, unsigned h, unsigned w, unsigned d,
                                      unsigned long long* plane, unsigned* y, unsigned* x,
                                      unsigned* dd) {
    *dd = (unsigned)(e % d);
    *x = (unsigned)(e / d % w);
    *y = (unsigned)(e / d / w % h);
    *plane = e / d / w / h;
}

// One thread per source element (plane, y, x, dd).
template <typename Z, typename S>
__device__ void fh_pack(const S* x, Z* z, unsigned h, unsigned w, unsigned d, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long p;
    unsigned y, xx, dd;
    fh_at(e, h, w, d, &p, &y, &xx, &dd);
    unsigned zy = (y + h - h / 2) % h, zx = (xx + w - w / 2) % w;
    z[((p * d + dd) * h + zy) * w + zx] = fh_lift<Z, S>(x, e);
}

#define FH_PACK(TAG, Z, S)                                                                       \
    extern "C" __global__ void fh_pack_##TAG(const S* x, Z* z, unsigned h, unsigned w,          \
                                             unsigned d, unsigned long long n) {                \
        fh_pack<Z, S>(x, z, h, w, d, n);                                                         \
    }
FH_PACK(c8, float2, float2)
FH_PACK(c16, double2, double2)
FH_PACK(f4, float2, float)
FH_PACK(f8, double2, double)
FH_PACK(u1, float2, unsigned char)
FH_PACK(i2, float2, short)
FH_PACK(u2, float2, unsigned short)
FH_PACK(i4, float2, int)

__device__ __forceinline__ float fh_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double fh_mul(double a, double b) { return __dmul_rn(a, b); }

// The transformed value of output element (plane, y, x, dd), fftshifted and scaled.
template <typename Z>
__device__ __forceinline__ Z fh_read(const Z* z, unsigned long long p, unsigned y, unsigned x,
                                     unsigned dd, unsigned h, unsigned w, unsigned d,
                                     typename fh_r<Z>::T s) {
    unsigned sy = (y + h - h / 2) % h, sx = (x + w - w / 2) % w;
    Z v = z[((p * d + dd) * h + sy) * w + sx];
    v.x = fh_mul(v.x, s);
    v.y = fh_mul(v.y, s);
    return v;
}

// Sync: out (B, 2C, H, W, D) reals [Re c, Im c] per coil; planes = B C.
template <typename Z>
__device__ void fh_stack(const Z* z, typename fh_r<Z>::T* out, unsigned c, unsigned h, unsigned w,
                         unsigned d, typename fh_r<Z>::T s, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long p;
    unsigned y, x, dd;
    fh_at(e, h, w, d, &p, &y, &x, &dd);
    Z v = fh_read(z, p, y, x, dd, h, w, d, s);
    unsigned long long b = p / c, cc = p % c, hwd = (unsigned long long)h * w * d;
    unsigned long long at = (unsigned long long)y * w * d + (unsigned long long)x * d + dd;
    out[(b * 2 * c + 2 * cc) * hwd + at] = rt_canon(v.x);
    out[(b * 2 * c + 2 * cc + 1) * hwd + at] = rt_canon(v.y);
}

template <typename Z>
__device__ void fh_unpack(const Z* z, Z* out, unsigned h, unsigned w, unsigned d,
                          typename fh_r<Z>::T s, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long p;
    unsigned y, x, dd;
    fh_at(e, h, w, d, &p, &y, &x, &dd);
    out[e] = rt_canon(fh_read(z, p, y, x, dd, h, w, d, s));
}

// Unshifted spectrum grids (planes D, H, W): centred position (i, j) of F[a][b] is
// ((a + H/2) % H, (b + W/2) % W).
template <typename Z>
__device__ void fh_window(Z* z, unsigned h, unsigned w, unsigned x0, unsigned y0, unsigned sx,
                          unsigned sy, typename fh_r<Z>::T s, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned b = (unsigned)(e % w), a = (unsigned)(e / w % h);
    unsigned i = (a + h / 2) % h, j = (b + w / 2) % w;
    Z v = z[e];
    if (i < x0 || i >= x0 + sx || j < y0 || j >= y0 + sy) {
        v.x = 0;
        v.y = 0;
    } else {
        v.x = fh_mul(v.x, s);
        v.y = fh_mul(v.y, s);
    }
    z[e] = v;
}

#define FH_Z(TAG, Z, T)                                                                          \
    extern "C" __global__ void fh_stack_##TAG(const Z* z, T* out, unsigned c, unsigned h,        \
                                              unsigned w, unsigned d, T s, unsigned long long n) { \
        fh_stack<Z>(z, out, c, h, w, d, s, n);                                                   \
    }                                                                                            \
    extern "C" __global__ void fh_unpack_##TAG(const Z* z, Z* out, unsigned h, unsigned w,       \
                                               unsigned d, T s, unsigned long long n) {         \
        fh_unpack<Z>(z, out, h, w, d, s, n);                                                     \
    }                                                                                            \
    extern "C" __global__ void fh_window_##TAG(Z* z, unsigned h, unsigned w, unsigned x0,        \
                                               unsigned y0, unsigned sx, unsigned sy, T s,       \
                                               unsigned long long n) {                           \
        fh_window<Z>(z, h, w, x0, y0, sx, sy, s, n);                                             \
    }
FH_Z(c8, float2, float)
FH_Z(c16, double2, double)

// K-space window copy of (planes, H, W, D) elements of one size.
template <typename E>
__device__ void fh_cut(const E* x, E* out, unsigned h, unsigned w, unsigned d, unsigned x0,
                       unsigned y0, unsigned sx, unsigned sy, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long p;
    unsigned y, xx, dd;
    fh_at(e, h, w, d, &p, &y, &xx, &dd);
    E zero{};
    out[e] = (y >= x0 && y < x0 + sx && xx >= y0 && xx < y0 + sy) ? x[e] : zero;
}
#define FH_CUT(N, E)                                                                             \
    extern "C" __global__ void fh_cut##N(const E* x, E* out, unsigned h, unsigned w, unsigned d, \
                                         unsigned x0, unsigned y0, unsigned sx, unsigned sy,     \
                                         unsigned long long n) {                                 \
        fh_cut<E>(x, out, h, w, d, x0, y0, sx, sy, n);                                           \
    }
FH_CUT(1, unsigned char)
FH_CUT(2, unsigned short)
FH_CUT(4, unsigned)
FH_CUT(8, unsigned long long)
FH_CUT(16, ulonglong2)

// MetaTaskUndersample: the unshifted spectrum times the scale where the centred (H, W) mask is
// set, zero elsewhere; then the fftshifted modulus (times the scale) into (planes, H, W, D).
template <typename Z>
__device__ void fh_mask(Z* z, const unsigned char* m, unsigned h, unsigned w,
                        typename fh_r<Z>::T s, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned b = (unsigned)(e % w), a = (unsigned)(e / w % h);
    unsigned i = (a + h / 2) % h, j = (b + w / 2) % w;
    Z v = z[e];
    if (m[(unsigned long long)i * w + j] == 0) {
        v.x = 0;
        v.y = 0;
    } else {
        v.x = fh_mul(v.x, s);
        v.y = fh_mul(v.y, s);
    }
    z[e] = v;
}
__device__ __forceinline__ float fh_abs(float2 v) { return hypot_cr(v.x, v.y); }
__device__ __forceinline__ double fh_abs(double2 v) { return hypot64_cr(v.x, v.y); }
template <typename Z>
__device__ void fh_mag(const Z* z, typename fh_r<Z>::T* out, unsigned h, unsigned w, unsigned d,
                       typename fh_r<Z>::T s, unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long p;
    unsigned y, x, dd;
    fh_at(e, h, w, d, &p, &y, &x, &dd);
    out[e] = rt_canon(fh_abs(fh_read(z, p, y, x, dd, h, w, d, s)));
}
#define FH_M(TAG, Z, T)                                                                          \
    extern "C" __global__ void fh_mask_##TAG(Z* z, const unsigned char* m, unsigned h,           \
                                             unsigned w, T s, unsigned long long n) {            \
        fh_mask<Z>(z, m, h, w, s, n);                                                            \
    }                                                                                            \
    extern "C" __global__ void fh_mag_##TAG(const Z* z, T* out, unsigned h, unsigned w,          \
                                            unsigned d, T s, unsigned long long n) {             \
        fh_mag<Z>(z, out, h, w, d, s, n);                                                        \
    }
FH_M(c8, float2, float)
FH_M(c16, double2, double)
