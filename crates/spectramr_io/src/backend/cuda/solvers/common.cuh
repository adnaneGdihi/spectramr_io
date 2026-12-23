// What every kernel module of the solvers shares: the strides, a coefficient and the chunked
// reduction.

typedef unsigned long long ULL;

#define SV_ITEMS(it, items) for (unsigned it = blockIdx.y; it < (items); it += gridDim.y)
#define SV_E (blockIdx.x * (ULL)blockDim.x + threadIdx.x)

__device__ __forceinline__ double sv_coef(const double* s, double k, unsigned item) {
    return s ? k * s[item] : k;
}
__device__ __forceinline__ double sv_abs(float2 z) {
    double a = z.x, b = z.y;
    return sqrt(a * a + b * b);
}
// Whether element e of an item lies in the (ch, cw) corner of its (h, w) plane.
__device__ __forceinline__ bool sv_in(ULL e, unsigned h, unsigned w, unsigned ch, unsigned cw) {
    if (ch == 0 || cw == 0) return false;
    unsigned p = (unsigned)(e % ((ULL)h * w));
    return p / w < ch && p % w < cw;
}

// Values one block reduces; `CHUNK` in mod.rs.
#define SV_CHUNK 4096u

struct SvMax {
    __device__ __forceinline__ double operator()(double a, double b) const {
        return (a != a || a > b) ? a : b;
    }
};

// One value per (item, chunk) of f over the item's n elements into out[item * chunks + chunk].
template <typename F, typename O>
__device__ __forceinline__ void sv_reduce(F f, O op, ULL n, unsigned items, double* out) {
    __shared__ double sh[256];
    ULL c = blockIdx.x, chunks = (n + SV_CHUNK - 1) / SV_CHUNK, from = c * SV_CHUNK;
    ULL to = min(n, from + SV_CHUNK);
    SV_ITEMS(it, items) {
        double acc = 0.0;
        for (ULL e = from + threadIdx.x; e < to; e += blockDim.x) acc = op(acc, f(it, e));
        double v = block_fold(acc, sh, op);
        __syncthreads();
        if (threadIdx.x == 0) out[it * chunks + c] = v;
    }
}
