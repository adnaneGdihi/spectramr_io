// PhysicsInformedMasking: each Re/Im channel pair of the k-space times the (n1, n2) mask,
// broadcast over D, by torch's complex-by-real product (mul_real); NaN written canonical. The
// unmasked copy and the re-interleaved complex target only move bytes.

#define PM_BODY(T, T2, MAKE)                                                                     \
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;            \
    if (i >= n) return;                                                                          \
    unsigned long long pair = i / block, r = i - pair * block;                                   \
    unsigned long long re = 2 * pair * block + r, im = re + block;                               \
    T2 z = rt_canon(mul_real(MAKE(x[re], x[im]), (T)m[r / d]));                                  \
    masked[re] = z.x;                                                                            \
    masked[im] = z.y;                                                                            \
    measured[re] = z.x;                                                                          \
    measured[im] = z.y;                                                                          \
    if (copy) {                                                                                  \
        copy[re] = x[re];                                                                        \
        copy[im] = x[im];                                                                        \
    }

extern "C" __global__ void pm_apply_f4(const float* x, float* masked, float* measured,
                                       float* copy, const float* m, unsigned long long block,
                                       unsigned long long d, unsigned long long n) {
    PM_BODY(float, float2, make_float2)
}

extern "C" __global__ void pm_apply_f8(const double* x, double* masked, double* measured,
                                       double* copy, const float* m, unsigned long long block,
                                       unsigned long long d, unsigned long long n) {
    PM_BODY(double, double2, make_double2)
}

// The (B, 1, n1, n2, D) label map and the (B,) realised acceleration.
extern "C" __global__ void pm_label(float* label, float* realised, const float* m, float value,
                                    unsigned long long block, unsigned long long d,
                                    unsigned long long b, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b) realised[i] = value;
    if (i < n) label[i] = m[(i % block) / d];
}

// A complex (B, C, per) target as (B, 2C, per) reals, Re then Im per coil (bytes moved).
extern "C" __global__ void pm_split_c8(const unsigned* t, unsigned* out, unsigned long long per,
                                       unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long c = i / per, p = i - c * per;
    out[2 * c * per + p] = t[2 * i];
    out[(2 * c + 1) * per + p] = t[2 * i + 1];
}

extern "C" __global__ void pm_split_c16(const unsigned long long* t, unsigned long long* out,
                                        unsigned long long per, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long c = i / per, p = i - c * per;
    out[2 * c * per + p] = t[2 * i];
    out[(2 * c + 1) * per + p] = t[2 * i + 1];
}
