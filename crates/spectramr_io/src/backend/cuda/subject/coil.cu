// CoilSubset / CoilDropout: x * keep as torch multiplies (a complex by w + 0i), the unit-RSS
// maps, the covariance mask and the reference copy. keep: per item `coils` bytes, then per item
// an any-dropped byte; an item that keeps every coil is copied.
__device__ __forceinline__ float ck_times(float v, float w) { return __fmul_rn(v, w); }
__device__ __forceinline__ double ck_times(double v, double w) { return __dmul_rn(v, w); }
__device__ __forceinline__ float2 ck_times(float2 v, float w) {
    return make_float2(__fsub_rn(__fmul_rn(v.x, w), __fmul_rn(v.y, 0.f)),
                       __fadd_rn(__fmul_rn(v.x, 0.f), __fmul_rn(v.y, w)));
}
__device__ __forceinline__ double2 ck_times(double2 v, double w) {
    return make_double2(__dsub_rn(__dmul_rn(v.x, w), __dmul_rn(v.y, 0.0)),
                        __dadd_rn(__dmul_rn(v.x, 0.0), __dmul_rn(v.y, w)));
}

// x (B, coils * per, post): grid (post blocks, B * coils * per rows).
template <typename T, typename R>
__device__ void ck_mask(const T* x, T* out, const unsigned char* keep, unsigned coils,
                        unsigned per, unsigned post) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= post) return;
    unsigned row = blockIdx.y, ch = coils * per, item = row / ch, coil = (row - item * ch) / per;
    unsigned long long i = (unsigned long long)row * post + v;
    const unsigned char* any = keep + (unsigned long long)coils * gridDim.y / ch;
    out[i] = any[item] ? ck_times(x[i], (R)keep[item * coils + coil]) : x[i];
}

__device__ __forceinline__ float ck_mag(float v) { return fabsf(v); }
__device__ __forceinline__ double ck_mag(double v) { return fabs(v); }
__device__ __forceinline__ float ck_mag(float2 v) { return hypot_cr(v.x, v.y); }
__device__ __forceinline__ double ck_mag(double2 v) { return hypot64_cr(v.x, v.y); }
__device__ __forceinline__ float ck_sqrt(float v) { return __fsqrt_rn(v); }
__device__ __forceinline__ double ck_sqrt(double v) { return __dsqrt_rn(v); }
__device__ __forceinline__ float ck_over(float v, float d) { return __fdiv_rn(v, d); }
__device__ __forceinline__ double ck_over(double v, double d) { return __ddiv_rn(v, d); }
__device__ __forceinline__ float2 ck_over(float2 v, float d) {
    float r = __fdiv_rn(1.f, d);
    return make_float2(__fmul_rn(v.x, r), __fmul_rn(v.y, r));
}
__device__ __forceinline__ double2 ck_over(double2 v, double d) {
    double r = __ddiv_rn(1.0, d);
    return make_double2(__dmul_rn(v.x, r), __dmul_rn(v.y, r));
}

// maps (B, coils, post) masked then over sqrt(sum |m|^2 + 1e-8), the coil sum in torch's
// outer-dimension order (groups of 16). One thread per (item, voxel): grid (post blocks, B).
template <typename T, typename R>
__device__ void ck_unit(const T* m, T* out, const unsigned char* keep, unsigned coils,
                        unsigned post, unsigned b) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x, item = blockIdx.y;
    if (v >= post) return;
    const unsigned char* kp = keep + item * coils;
    const T* s = m + (unsigned long long)item * coils * post + v;
    T* o = out + (unsigned long long)item * coils * post + v;
    if (!keep[(unsigned long long)coils * b + item]) {
        for (unsigned c = 0; c < coils; ++c) o[(unsigned long long)c * post] = s[(unsigned long long)c * post];
        return;
    }
    R acc = 0;
    for (unsigned g = 0; g < coils; g += 16) {
        R part = 0;
        for (unsigned c = g; c < min(g + 16, coils); ++c) {
            R a = ck_mag(ck_times(s[(unsigned long long)c * post], (R)kp[c]));
            part = part + a * a;
        }
        acc = g == 0 ? part : acc + part;
    }
    R d = ck_sqrt(acc + (R)1e-8);
    for (unsigned c = 0; c < coils; ++c)
        o[(unsigned long long)c * post] = ck_over(ck_times(s[(unsigned long long)c * post], (R)kp[c]), d);
}

// The magnitude of unit complex64 maps, items without a drop keeping their own magnitude.
extern "C" __global__ void ck_abs(const float2* unit, const float* own, float* out,
                                  const unsigned char* keep, unsigned coils, unsigned b,
                                  unsigned long long per) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= per * b) return;
    unsigned item = (unsigned)(i / per);
    out[i] = keep[(unsigned long long)coils * b + item] ? hypot_cr(unit[i].x, unit[i].y) : own[i];
}

extern "C" __global__ void ck_abs16(const double2* unit, const double* own, double* out,
                                    const unsigned char* keep, unsigned coils, unsigned b,
                                    unsigned long long per) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= per * b) return;
    unsigned item = (unsigned)(i / per);
    out[i] = keep[(unsigned long long)coils * b + item] ? hypot64_cr(unit[i].x, unit[i].y) : own[i];
}

// cov (B, coils, coils) * (keep_i & keep_j).
template <typename T, typename R>
__device__ void ck_cov(const T* x, T* out, const unsigned char* keep, unsigned coils, unsigned b) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long nn = (unsigned long long)coils * coils;
    if (t >= nn * b) return;
    unsigned item = (unsigned)(t / nn), q = (unsigned)(t - item * nn), i = q / coils, j = q % coils;
    const unsigned char* kp = keep + item * coils;
    bool any = keep[(unsigned long long)coils * b + item];
    out[t] = any ? ck_times(x[t], (R)(kp[i] && kp[j])) : x[t];
}

#define CK_TYPE(TAG, T, R)                                                                      \
    extern "C" __global__ void ck_mask_##TAG(const T* x, T* out, const unsigned char* keep,     \
                                             unsigned coils, unsigned per, unsigned post) {      \
        ck_mask<T, R>(x, out, keep, coils, per, post);                                          \
    }                                                                                           \
    extern "C" __global__ void ck_cov_##TAG(const T* x, T* out, const unsigned char* keep,      \
                                            unsigned coils, unsigned b) {                       \
        ck_cov<T, R>(x, out, keep, coils, b);                                                   \
    }
CK_TYPE(f4, float, float)
CK_TYPE(f8, double, double)
CK_TYPE(c8, float2, float)
CK_TYPE(c16, double2, double)
#define CK_UNIT(TAG, T, R)                                                                      \
    extern "C" __global__ void ck_unit_##TAG(const T* m, T* out, const unsigned char* keep,     \
                                             unsigned coils, unsigned post, unsigned b) {       \
        ck_unit<T, R>(m, out, keep, coils, post, b);                                            \
    }
CK_UNIT(f4, float, float)
CK_UNIT(f8, double, double)
CK_UNIT(c8, float2, float)
CK_UNIT(c16, double2, double)

extern "C" __global__ void ck_copy(const unsigned char* x, unsigned char* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];
}
