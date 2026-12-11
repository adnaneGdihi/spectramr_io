// Sim2Rank / DigitalTwin layout: one item of `(B, C, W, H, D)` against its canonical `(D, C, PE, RO)`
// (`PE` is `W` when `pe_w`, else `H`); `back` reads the canonical layout and writes the image one.
#define S2_CANON(NAME, T)                                                                         \
extern "C" __global__ void NAME(const T* src, T* dst, unsigned c, unsigned w, unsigned h,          \
                                unsigned d, unsigned pe_w, unsigned back, unsigned long long n) { \
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;             \
    if (i >= n) return;                                                                           \
    unsigned long long per = (unsigned long long)c * w * h * d;                                   \
    unsigned long long b = i / per, r = i % per;                                                  \
    unsigned dd = r % d; r /= d;                                                                  \
    unsigned hh = r % h; r /= h;                                                                  \
    unsigned ww = r % w;                                                                          \
    unsigned cc = r / w;                                                                          \
    unsigned p = pe_w ? ww : hh, q = pe_w ? hh : ww, np = pe_w ? w : h, nr = pe_w ? h : w;        \
    unsigned long long j = b * per + (((unsigned long long)dd * c + cc) * np + p) * nr + q;       \
    if (back) dst[i] = src[j]; else dst[j] = src[i];                                              \
}
S2_CANON(s2_canon4, unsigned)
S2_CANON(s2_canon8, unsigned long long)

// Item status 1 where a float32 input value is negative (the host's `a < 0.0`: NaN and -0 pass).
extern "C" __global__ void s2_negative(const float* x, int* status, unsigned long long per,
                                       unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i < n && x[i] < 0.0f) status[i / per] = 1;
}

// Item `k`'s status from a degradation call's `d` codes: the first non-zero, plus `base`, unless
// an earlier check already failed the item (the host raises on that one first).
extern "C" __global__ void s2_fold(const int* sd, unsigned d, int* status, unsigned k, unsigned base) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || status[k] != 0) return;
    for (unsigned j = 0; j < d; ++j) {
        if (sd[j] != 0) { status[k] = (int)base + sd[j]; return; }
    }
}
