// GraphEncodingTransform (transforms/device/graph.rs): one thread per (item, slice, node, column)
// of graph_nodes (B, D, keep, 5): [Re, Im, Kx, Ky, 1] of node q (the uploaded index, or the
// row itself), an integer source rounded to float32 as Rust's `as f32`.
__device__ __forceinline__ float ge_conv(float v) { return v; }
__device__ __forceinline__ double ge_conv(double v) { return v; }
__device__ __forceinline__ float2 ge_conv(float2 v) { return v; }
__device__ __forceinline__ double2 ge_conv(double2 v) { return v; }
__device__ __forceinline__ float ge_conv(signed char v) { return (float)v; }
__device__ __forceinline__ float ge_conv(unsigned char v) { return (float)v; }
__device__ __forceinline__ float ge_conv(short v) { return (float)v; }
__device__ __forceinline__ float ge_conv(unsigned short v) { return (float)v; }
__device__ __forceinline__ float ge_conv(int v) { return __int2float_rn(v); }
__device__ __forceinline__ float ge_conv(unsigned v) { return __uint2float_rn(v); }
__device__ __forceinline__ float ge_conv(long long v) { return __ll2float_rn(v); }
__device__ __forceinline__ float ge_conv(unsigned long long v) { return __ull2float_rn(v); }
__device__ __forceinline__ void ge_real(float* o, float v) { *o = v; }
__device__ __forceinline__ void ge_real(double* o, float v) { *o = (double)v; }
__device__ __forceinline__ void ge_real(float2* o, float v) { *o = make_float2(v, 0.f); }
__device__ __forceinline__ void ge_real(double2* o, float v) { *o = make_double2((double)v, 0.0); }

template <typename S, typename T>
__device__ void ge_nodes(const S* x, T* y, const float* kx, const int* perm, unsigned c,
                         unsigned h, unsigned w, unsigned d, unsigned keep, unsigned permuted,
                         unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned col = (unsigned)(e % 5);
    unsigned long long row = e / 5;
    unsigned r = (unsigned)(row % keep);
    unsigned long long bd = row / keep;
    unsigned dd = (unsigned)(bd % d);
    unsigned long long b = bd / d;
    unsigned q = permuted ? (unsigned)perm[bd * keep + r] : r;
    unsigned hi = q / w, wi = q % w;
    const S* xb = x + b * c * h * w * d;
    if (col < 2) {
        if (col == 1 && c < 2) {
            ge_real(&y[e], 0.f);
            return;
        }
        y[e] = rt_canon(ge_conv(xb[(((unsigned long long)col * h + hi) * w + wi) * d + dd]));
    } else {
        ge_real(&y[e], col == 2 ? kx[wi] : (col == 3 ? kx[w + hi] : 1.f));
    }
}
#define GE(TAG, S, T)                                                                            \
    extern "C" __global__ void ge_nodes_##TAG(const S* x, T* y, const float* kx, const int* p,  \
                                              unsigned c, unsigned h, unsigned w, unsigned d,    \
                                              unsigned keep, unsigned pm, unsigned long long n) { \
        ge_nodes<S, T>(x, y, kx, p, c, h, w, d, keep, pm, n);                                    \
    }
GE(0, float, float)
GE(1, double, double)
GE(2, float2, float2)
GE(3, double2, double2)
GE(4, signed char, float)
GE(5, unsigned char, float)
GE(6, short, float)
GE(7, unsigned short, float)
GE(8, int, float)
GE(9, unsigned, float)
GE(10, long long, float)
GE(11, unsigned long long, float)

// The subsample order on the device: the first `keep` entries of rng/draw.rs's top-down
// Fisher-Yates over n nodes, per chain (item, slice). Step t = n-1..1 draws j_t below t+1 from
// word s = n-1-t of sub-stream (D_PERM, slice), counter [slice, 0, 7, s/2]. Rejection (p < 2^-32
// per draw) shifts later words, so a chain that sees one is redone in order by one thread.
// Steps t >= keep only matter through first[x] = the smallest t > x with j_t = x (stored n - t,
// 0 = none): the prefix value after them is x followed along first[]; steps t < keep then run
// in order on the prefix.
__device__ __forceinline__ u64 ge_word(u64 seed, u64 slice, u64 s) {
    u32 c[4] = {(u32)slice, (u32)(slice >> 32), 7u, (u32)(s >> 1)};
    philox(c, (u32)seed, (u32)(seed >> 32));
    unsigned l = (unsigned)(s & 1);
    return ((u64)c[2 * l] << 32) | (u64)c[2 * l + 1];
}

extern "C" __global__ void ge_draw(const u64* seeds, unsigned* first, unsigned* jlow,
                                   unsigned* flag, unsigned d, unsigned n, unsigned keep,
                                   unsigned long long total) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    unsigned long long ch = e / (n - 1);
    unsigned s = (unsigned)(e % (n - 1)), t = n - 1 - s;
    u64 x = ge_word(seeds[ch / d], ch % d, s), bound = (u64)t + 1;
    u64 lo = x * bound, j = __umul64hi(x, bound);
    if (lo < (0ull - bound) % bound) atomicOr(&flag[ch], 1u);
    if (t >= keep) {
        if (j != t) atomicMax(&first[ch * n + j], n - t);
    } else {
        jlow[ch * keep + t] = (unsigned)j;
    }
}

#define GE_SHARED 8192
extern "C" __global__ void ge_order(const u64* seeds, unsigned* first, const unsigned* jlow,
                                    const unsigned* flag, int* idx, unsigned d, unsigned n,
                                    unsigned keep) {
    unsigned ch = blockIdx.x;
    unsigned* f = first + (unsigned long long)ch * n;
    int* o = idx + (unsigned long long)ch * keep;
    if (flag[ch]) {
        if (threadIdx.x != 0) return;
        u64 seed = seeds[ch / d], k = 0;
        for (unsigned q = 0; q < n; ++q) f[q] = q;
        for (unsigned t = n - 1; t >= 1; --t) {
            u64 bound = (u64)t + 1, thr = (0ull - bound) % bound, x, j;
            do { x = ge_word(seed, ch % d, k++); j = __umul64hi(x, bound); } while (x * bound < thr);
            unsigned v = f[t]; f[t] = f[j]; f[j] = v;
        }
        for (unsigned i = 0; i < keep; ++i) o[i] = (int)f[i];
        return;
    }
    // The in-order steps run on a shared-memory copy of the prefix when it fits (32 KiB).
    __shared__ int sh[GE_SHARED];
    int* q = keep <= GE_SHARED ? sh : o;
    for (unsigned i = threadIdx.x; i < keep; i += blockDim.x) {
        unsigned x = i, g;
        while ((g = f[x]) != 0) x = n - g;
        q[i] = (int)x;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned* jl = jlow + (unsigned long long)ch * keep;
        for (unsigned t = keep - 1; t >= 1; --t) {
            unsigned j = jl[t];
            int v = q[t]; q[t] = q[j]; q[j] = v;
        }
    }
    __syncthreads();
    if (q == sh)
        for (unsigned i = threadIdx.x; i < keep; i += blockDim.x) o[i] = sh[i];
}
