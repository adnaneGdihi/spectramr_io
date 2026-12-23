// PhysicsInformedMasking in one launch: each Re/Im channel pair of the k-space times the (n1, n2)
// mask (bits, LSB first), broadcast over D, by torch's complex-by-real product (mul_real), NaN
// written canonical; the same threads write the unmasked copy, the label map and the realised
// acceleration. The copy and the re-interleaved complex target only move bytes.
//
// The equispaced pattern adds two launches before it: pm_lines flags each item's acquired lines
// (acquired.cu's line_bits, ORed over coils and slices) and pm_window turns the flags into 0/1
// lines, the realised acceleration and the status; pm_within then masks by bits times lines.

__device__ __forceinline__ float pm_bin(const unsigned char* m, unsigned long long q) {
    return (float)((m[q >> 3] >> (q & 7)) & 1u);
}

#define PM_SHARED(item, q) pm_bin(m, q)
#define PM_WITHIN(item, q)                                                                       \
    (pm_bin(m, q) * (float)on[(item) * lines + (rows ? (q) / n2 : (q) % n2)])

#define PM_BODY(T, T2, MAKE, BIN)                                                                \
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;            \
    if (i < cells) label[i] = BIN(i / block, (i % block) / d);                                   \
    if (i >= n) return;                                                                          \
    unsigned long long pair = i / block, r = i - pair * block;                                   \
    unsigned long long re = 2 * pair * block + r, im = re + block;                               \
    T2 z = rt_canon(mul_real(MAKE(x[re], x[im]), (T)BIN(pair / coils, r / d)));                  \
    masked[re] = z.x;                                                                            \
    masked[im] = z.y;                                                                            \
    measured[re] = z.x;                                                                          \
    measured[im] = z.y;                                                                          \
    if (copy) {                                                                                  \
        copy[re] = x[re];                                                                        \
        copy[im] = x[im];                                                                        \
    }

#define PM_REALISED                                                                              \
    unsigned long long at = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;           \
    if (at < b) realised[at] = value;

extern "C" __global__ void pm_apply_f4(const float* x, float* masked, float* measured,
                                       float* copy, float* label, float* realised,
                                       const unsigned char* m, float value,
                                       unsigned long long block, unsigned long long d,
                                       unsigned long long b, unsigned long long cells,
                                       unsigned long long n) {
    PM_REALISED
    PM_BODY(float, float2, make_float2, PM_SHARED)
}

extern "C" __global__ void pm_apply_f8(const double* x, double* masked, double* measured,
                                       double* copy, float* label, float* realised,
                                       const unsigned char* m, float value,
                                       unsigned long long block, unsigned long long d,
                                       unsigned long long b, unsigned long long cells,
                                       unsigned long long n) {
    PM_REALISED
    PM_BODY(double, double2, make_double2, PM_SHARED)
}

// Flags of each item's lines, (B, lines): bit 0 a NaN, bit 1 a non-zero, over coils and slices.
#define PM_LINES(T)                                                                              \
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;            \
    if (i >= n) return;                                                                          \
    unsigned long long pair = i / block, r = i - pair * block, q = r / d;                        \
    unsigned long long re = 2 * pair * block + r;                                                \
    or_flag(on + pair / coils * lines + (rows ? q / n2 : q % n2), line_bits<T>(x[re], x[re + block]));

extern "C" __global__ void pm_lines_f4(const float* x, unsigned* on, unsigned long long block,
                                       unsigned long long d, unsigned long long coils,
                                       unsigned long long lines, unsigned long long n2,
                                       unsigned rows, unsigned long long n) {
    PM_LINES(float)
}

extern "C" __global__ void pm_lines_f8(const double* x, unsigned* on, unsigned long long block,
                                       unsigned long long d, unsigned long long coils,
                                       unsigned long long lines, unsigned long long n2,
                                       unsigned rows, unsigned long long n) {
    PM_LINES(double)
}

// One thread per item: the flags become 0/1 lines, the realised acceleration counts acquired over
// sampled lines, and the status is the host's LineFault in its order (none, gap, band, empty).
extern "C" __global__ void pm_window(unsigned* on, const unsigned char* m, float* realised, int* st,
                                     unsigned long long lines, unsigned long long bins_per_line,
                                     unsigned band0, unsigned band1, unsigned b) {
    unsigned item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= b) return;
    unsigned* f = on + item * lines;
    unsigned long long first = lines, end = 0, acquired = 0, sampled = 0;
    for (unsigned long long l = 0; l < lines; ++l) {
        unsigned hit = f[l] == 2u;
        f[l] = hit;
        if (!hit) continue;
        if (first == lines) first = l;
        end = l + 1;
        ++acquired;
        sampled += pm_bin(m, l * bins_per_line) != 0.0f;
    }
    int code = 0;
    if (acquired == 0) code = 1;
    else if (acquired != end - first) code = 2;
    else if (band0 < band1 && (band0 < first || band1 > end)) code = 3;
    else if (sampled == 0) code = 4;
    st[item] = code;
    realised[item] = (float)((double)acquired / (double)(sampled ? sampled : 1));
}

#define PM_WITHIN_KERNEL(NAME, T, T2, MAKE)                                                      \
    extern "C" __global__ void NAME(                                                             \
        const T* x, T* masked, T* measured, T* copy, float* label, const unsigned* on,           \
        const unsigned char* m, unsigned long long block, unsigned long long d,                  \
        unsigned long long coils, unsigned long long lines, unsigned long long n2, unsigned rows, \
        unsigned long long cells, unsigned long long n) {                                        \
        PM_BODY(T, T2, MAKE, PM_WITHIN)                                                          \
    }

PM_WITHIN_KERNEL(pm_within_f4, float, float2, make_float2)
PM_WITHIN_KERNEL(pm_within_f8, double, double2, make_double2)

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
