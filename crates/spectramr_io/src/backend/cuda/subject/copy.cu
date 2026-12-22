// Strided copies of the relabel/concatenate stages (`transforms::device::copies`): six axes in
// canonical order, the last one the destination's unit-stride run. grid (blocks over the last
// axis, rows over the other five, grid-strided); tab adds one source offset per axis-0 index.
typedef long long lf_i64;
struct lf_b16 { unsigned long long a, b; };

struct lf_h { unsigned short v; };
template <typename S, typename D> __device__ __forceinline__ D lf_conv(S v) { return (D)v; }
template <> __device__ __forceinline__ lf_h lf_conv<float, lf_h>(float v) { return {f2h(v)}; }
template <> __device__ __forceinline__ lf_h lf_conv<double, lf_h>(double v) {
    return {d2h_torch(v)};
}
template <> __device__ __forceinline__ float lf_conv<unsigned short, float>(unsigned short v) {
    return h2f(v);
}
template <> __device__ __forceinline__ double lf_conv<unsigned short, double>(unsigned short v) {
    return (double)h2f(v);
}
template <> __device__ __forceinline__ float lf_conv<double, float>(double v) {
    return __double2float_rn(v);
}

template <typename S, typename D>
__device__ void lf_copy(const S* x, D* y, unsigned n0, unsigned n1, unsigned n2, unsigned n3,
                        unsigned n4, unsigned n5, lf_i64 s0, lf_i64 s1, lf_i64 s2, lf_i64 s3,
                        lf_i64 s4, lf_i64 s5, lf_i64 d0, lf_i64 d1, lf_i64 d2, lf_i64 d3,
                        lf_i64 d4, lf_i64 d5, lf_i64 so, lf_i64 dof, const lf_i64* tab) {
    unsigned i5 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i5 >= n5) return;
    unsigned long long rows = (unsigned long long)n0 * n1 * n2 * n3 * n4;
    for (unsigned long long r = blockIdx.y; r < rows; r += gridDim.y) {
        unsigned long long t = r;
        unsigned c4 = (unsigned)(t % n4); t /= n4;
        unsigned c3 = (unsigned)(t % n3); t /= n3;
        unsigned c2 = (unsigned)(t % n2); t /= n2;
        unsigned c1 = (unsigned)(t % n1);
        unsigned c0 = (unsigned)(t / n1);
        lf_i64 src = so + c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3 + c4 * s4 + (lf_i64)i5 * s5;
        lf_i64 dst = dof + c0 * d0 + c1 * d1 + c2 * d2 + c3 * d3 + c4 * d4 + (lf_i64)i5 * d5;
        if (tab) src += tab[c0];
        y[dst] = lf_conv<S, D>(x[src]);
    }
}

#define LF_COPY(TAG, S, D)                                                                        \
    extern "C" __global__ void lf_copy_##TAG(                                                    \
        const S* x, D* y, unsigned n0, unsigned n1, unsigned n2, unsigned n3, unsigned n4,       \
        unsigned n5, lf_i64 s0, lf_i64 s1, lf_i64 s2, lf_i64 s3, lf_i64 s4, lf_i64 s5,           \
        lf_i64 d0, lf_i64 d1, lf_i64 d2, lf_i64 d3, lf_i64 d4, lf_i64 d5, lf_i64 so,             \
        lf_i64 dof, const lf_i64* tab) {                                                         \
        lf_copy<S, D>(x, y, n0, n1, n2, n3, n4, n5, s0, s1, s2, s3, s4, s5, d0, d1, d2, d3, d4,  \
                      d5, so, dof, tab);                                                         \
    }
LF_COPY(b1, unsigned char, unsigned char)
LF_COPY(b2, unsigned short, unsigned short)
LF_COPY(b4, unsigned int, unsigned int)
LF_COPY(b8, unsigned long long, unsigned long long)
LF_COPY(b16, lf_b16, lf_b16)
LF_COPY(h_f, unsigned short, float)
LF_COPY(h_d, unsigned short, double)
LF_COPY(f_d, float, double)
LF_COPY(d_f, double, float)
LF_COPY(f_h, float, lf_h)
LF_COPY(d_h, double, lf_h)
