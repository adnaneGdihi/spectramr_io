// AcquiredMeasurement on the device (transforms/project/acquired.rs). A line of slice s is
// acquired when some coefficient on it has re^2 + im^2 > 0 and none is NaN; the squares are
// rounded as the host's (explicit _rn intrinsics, no contraction). Flags per (item, slice, line):
// bit 0 a NaN, bit 1 a non-zero; the OR is order-free, so the result is deterministic.

__device__ __forceinline__ void or_flag(unsigned int* f, unsigned int bits) {
    // A plain read first: once a slot holds the bits, the remaining threads skip the atomic.
    if (bits && (*(volatile unsigned int*)f & bits) != bits) atomicOr(f, bits);
}

template <typename T>
__device__ __forceinline__ unsigned int line_bits(T re, T im);

template <>
__device__ __forceinline__ unsigned int line_bits<float>(float re, float im) {
    float m = __fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im));
    return (m != m ? 1u : 0u) | (m > 0.0f ? 2u : 0u);
}

template <>
__device__ __forceinline__ unsigned int line_bits<double>(double re, double im) {
    double m = __dadd_rn(__dmul_rn(re, re), __dmul_rn(im, im));
    return (m != m ? 1u : 0u) | (m > 0.0 ? 2u : 0u);
}

// One thread per complex coefficient of x (B, C, n1, n2, D): both copies written, both axes'
// line flags raised. A real x holds coil c's re/im in channels 2c / 2c+1 (`cc` = complex coils).
template <typename T>
__device__ void am_scan(const T* x, T* a, T* m, unsigned int* fpe, unsigned int* fro,
                        unsigned long long n, unsigned int cc, unsigned int n1, unsigned int n2,
                        unsigned int d, unsigned int real, unsigned int pe_last) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long plane = (unsigned long long)n1 * n2 * d;
    unsigned long long p = e % plane, bc = e / plane;
    unsigned int b = (unsigned int)(bc / cc);
    T re, im;
    if (real) {
        unsigned long long r = (bc * 2) * plane + p, i = r + plane;
        re = x[r]; im = x[i];
        a[r] = re; a[i] = im; m[r] = re; m[i] = im;
    } else {
        re = x[2 * e]; im = x[2 * e + 1];
        a[2 * e] = re; a[2 * e + 1] = im; m[2 * e] = re; m[2 * e + 1] = im;
    }
    unsigned int s = (unsigned int)(p % d), j = (unsigned int)((p / d) % n2),
                 i = (unsigned int)(p / ((unsigned long long)n2 * d));
    unsigned int bits = line_bits<T>(re, im);
    unsigned int npe = pe_last ? n2 : n1, nro = pe_last ? n1 : n2;
    unsigned long long bs = (unsigned long long)b * d + s;
    or_flag(fpe + bs * npe + (pe_last ? j : i), bits);
    or_flag(fro + bs * nro + (pe_last ? i : j), bits);
}

extern "C" __global__ void am_scan_f32(const float* x, float* a, float* m, unsigned int* fpe,
                                       unsigned int* fro, unsigned long long n, unsigned int cc,
                                       unsigned int n1, unsigned int n2, unsigned int d,
                                       unsigned int real, unsigned int pe_last) {
    am_scan<float>(x, a, m, fpe, fro, n, cc, n1, n2, d, real, pe_last);
}

extern "C" __global__ void am_scan_f64(const double* x, double* a, double* m, unsigned int* fpe,
                                       unsigned int* fro, unsigned long long n, unsigned int cc,
                                       unsigned int n1, unsigned int n2, unsigned int d,
                                       unsigned int real, unsigned int pe_last) {
    am_scan<double>(x, a, m, fpe, fro, n, cc, n1, n2, d, real, pe_last);
}

// mask (B, 1, n1, n2, D): 1 where the slice's line is acquired (non-zero and no NaN).
extern "C" __global__ void am_mask(const unsigned int* fpe, float* mask, unsigned long long n,
                                   unsigned int n1, unsigned int n2, unsigned int d,
                                   unsigned int pe_last) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long plane = (unsigned long long)n1 * n2 * d;
    unsigned long long b = e / plane, p = e % plane;
    unsigned int s = (unsigned int)(p % d), j = (unsigned int)((p / d) % n2),
                 i = (unsigned int)(p / ((unsigned long long)n2 * d));
    unsigned int npe = pe_last ? n2 : n1;
    mask[e] = fpe[(b * d + s) * npe + (pe_last ? j : i)] == 2u ? 1.0f : 0.0f;
}

// Status per item, the host's checks in order: a slice without a line (1), else every
// phase-encode line acquired beside an empty readout line (`swapped`).
extern "C" __global__ void am_status(const unsigned int* fpe, const unsigned int* fro, int* st,
                                     unsigned int nb, unsigned int d, unsigned int npe,
                                     unsigned int nro, int swapped) {
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    bool every_pe = true, every_ro = true;
    int code = 0;
    for (unsigned int s = 0; s < d && code == 0; ++s) {
        const unsigned int* f = fpe + ((unsigned long long)b * d + s) * npe;
        bool any = false;
        for (unsigned int l = 0; l < npe; ++l) {
            bool on = f[l] == 2u;
            any |= on;
            every_pe &= on;
        }
        if (!any) code = 1;
        const unsigned int* g = fro + ((unsigned long long)b * d + s) * nro;
        for (unsigned int l = 0; l < nro; ++l) every_ro &= g[l] == 2u;
    }
    if (code == 0 && every_pe && !every_ro) code = swapped;
    st[b] = code;
}
