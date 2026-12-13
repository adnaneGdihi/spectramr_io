// RepetitionAverage / RepetitionTarget (transforms/device/rep_nex.rs). Grids: rn_rot (planes,
// items * n) blocks of 256; rn_comb (values, items).
// rn_rot: one block per (plane p, served position j, item b): the float64 inner product
// sum view_j conj(view_0) over the plane, reduced in a fixed tree (deterministic; the host sums
// in sequence, so the sum may differ by float64 rounding), then (cos t, -sin t) of t = atan2
// rounded to T. rn_comb: one thread per complex value of an output slab: the item's terms summed
// in order in T, each rotated as the host's rotate (every product and sum rounded on its own),
// then times the item's scale unless it is NaN.
template <typename T> struct rn_c { T re, im; };

template <typename T>
__device__ void rn_rot(const T* x, const long long* voff, T* rot, unsigned n, unsigned planes,
                       unsigned long long len) {
    unsigned p = blockIdx.x, j = blockIdx.y % n, b = blockIdx.y / n;
    const T* q = x + 2 * (voff[(unsigned long long)b * n] + (long long)p * len);
    const T* r = x + 2 * (voff[(unsigned long long)b * n + j] + (long long)p * len);
    double re = 0.0, im = 0.0;
    for (unsigned long long i = threadIdx.x; i < len; i += blockDim.x) {
        double ar = (double)r[2 * i], ai = (double)r[2 * i + 1];
        double br = (double)q[2 * i], bi = (double)q[2 * i + 1];
        re = __dadd_rn(re, __dadd_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi)));
        im = __dadd_rn(im, __dadd_rn(__dmul_rn(ai, br), -__dmul_rn(ar, bi)));
    }
    __shared__ double sr[256], si[256];
    sr[threadIdx.x] = re;
    si[threadIdx.x] = im;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sr[threadIdx.x] = __dadd_rn(sr[threadIdx.x], sr[threadIdx.x + s]);
            si[threadIdx.x] = __dadd_rn(si[threadIdx.x], si[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double t = atan2(si[0], sr[0]);
        T* o = rot + 2 * (((unsigned long long)b * n + j) * planes + p);
        o[0] = (T)cos(t);
        o[1] = (T)(-sin(t));
    }
}

__device__ __forceinline__ float rn_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double rn_mul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ float rn_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double rn_add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ float rn_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ double rn_sub(double a, double b) { return __dsub_rn(a, b); }

template <typename T>
__device__ void rn_comb(const T* x, const long long* voff, const T* rot, T* out, const int* terms,
                        const double* scale, unsigned n, unsigned c, unsigned long long len,
                        unsigned long long per, unsigned long long item_stride,
                        unsigned long long slice_stride, unsigned long long part_off) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= per) return;
    unsigned b = blockIdx.y;
    unsigned long long plane_sz = (unsigned long long)c * len;
    unsigned long long s = e / plane_sz, rem = e - s * plane_sz, p = e / len;
    const int* t = terms + (unsigned long long)b * n;
    T are = (T)0, aim = (T)0;
    bool computed = false;  // a scaled or rotated lane is computed; a lone copy keeps its bytes
    for (unsigned k = 0; k < n && t[k] >= 0; ++k) {
        unsigned j = (unsigned)t[k] >> 1;
        const T* z = x + 2 * (voff[(unsigned long long)b * n + j] + (long long)e);
        T zr = z[0], zi = z[1];
        if (t[k] & 1) {
            computed = true;
            const T* cs = rot + 2 * (((unsigned long long)b * n + j) * (per / len) + p);
            T co = cs[0], si = cs[1];
            T nr = rn_sub(rn_mul(zr, co), rn_mul(zi, si));
            T ni = rn_add(rn_mul(zr, si), rn_mul(zi, co));
            zr = nr;
            zi = ni;
        }
        if (k == 0) {
            are = zr;
            aim = zi;
        } else {
            are = rn_add(are, zr);
            aim = rn_add(aim, zi);
        }
    }
    double sc = scale[b];
    if (!(sc != sc)) {
        computed = true;
        T k = (T)sc;
        are = rn_mul(are, k);
        aim = rn_mul(aim, k);
    }
    T* o = out + 2 * (b * item_stride + part_off + s * slice_stride + rem);
    o[0] = computed ? rt_canon(are) : are;
    o[1] = computed ? rt_canon(aim) : aim;
}

#define RN(TAG, T)                                                                               \
    extern "C" __global__ void rn_rot_##TAG(const T* x, const long long* voff, T* rot, unsigned n, \
                                            unsigned planes, unsigned long long len) {           \
        rn_rot<T>(x, voff, rot, n, planes, len);                                                 \
    }                                                                                            \
    extern "C" __global__ void rn_comb_##TAG(                                                    \
        const T* x, const long long* voff, const T* rot, T* out, const int* terms,               \
        const double* scale, unsigned n, unsigned c, unsigned long long len,                     \
        unsigned long long per, unsigned long long item_stride, unsigned long long slice_stride, \
        unsigned long long part_off) {                                                           \
        rn_comb<T>(x, voff, rot, out, terms, scale, n, c, len, per, item_stride, slice_stride,   \
                   part_off);                                                                    \
    }
RN(f, float)
RN(d, double)
