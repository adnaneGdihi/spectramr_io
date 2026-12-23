// The Hermitian eigh for 32 < n, complex64 or complex128 in and out, float64 inside: one block per matrix runs
// eb_run (eigh_blk.cu). The contract is eigh_jacobi.cu's: lower triangle read, w ascending, the
// component of largest magnitude of every eigenvector (the first on ties) real and positive (not
// eg_fix_phase's first-significant rule), NaN for a non-finite or unconverged matrix.
#define EL_THREADS 256

__device__ __forceinline__ void el_put(float2& o, double2 z) { o = make_float2((float)z.x, (float)z.y); }
__device__ __forceinline__ void el_put(double2& o, double2 z) { o = z; }

// Block x solves matrix first + x in scratch slot x.
template <typename V, typename T>
__device__ void el_body(const V* __restrict__ a, T* __restrict__ w, V* __restrict__ vout,
                        double2* scratch, u64 first, unsigned int size, const double* flags) {
    __shared__ int flag;
    int n = (int)size, tid = threadIdx.x, nt = blockDim.x;
    u64 b = first + blockIdx.x, nn = (u64)n * n;
    if (flags && flags[b] == 0.0) return;
    Eb eb = eb_make(scratch + blockIdx.x * eb_words(n), n, tid, nt);
    if (tid == 0) flag = 0;
    __syncthreads();
    if (!eb_load(eb, a + b * nn)) flag = 1;
    __syncthreads();
    int bad = flag ? EG_NONFINITE : eb_run(eb);
    T* wb = w + b * n;
    V* vb = vout + b * nn;
    for (int j = tid; j < n; j += nt) {
        int ref = 0;
        double best = -1.0;
        for (int r = 0; r < n; ++r) {
            double m2 = cnorm(eb.v[(u64)r * n + j]);
            if (m2 > best) { best = m2; ref = r; }
        }
        double2 z = eb.v[(u64)ref * n + j];
        double mz = __dsqrt_rn(best);
        double2 rot = mz > 0.0 ? make_double2(z.x / mz, -z.y / mz) : cone();
        wb[j] = bad ? (T)RT_NAN_F : (T)eb.w[j];
        for (int r = 0; r < n; ++r) {
            double2 o = r == ref ? make_double2(mz, 0.0) : cmul(eb.v[(u64)r * n + j], rot);
            el_put(vb[(u64)r * n + j], bad ? make_double2(RT_NAN_F, RT_NAN_F) : o);
        }
    }
}

// eigh_large_<c64|c128>(a, w, v, scratch, first, n, flags); flags null takes every matrix.
#define EL_KERNEL(NAME, V, T)                                                                      \
    extern "C" __global__ void __launch_bounds__(EL_THREADS)                                       \
    NAME(const V* __restrict__ a, T* __restrict__ w, V* __restrict__ v, double2* scratch,          \
         u64 first, unsigned int size, const double* flags) {                                      \
        el_body(a, w, v, scratch, first, size, flags);                                             \
    }
EL_KERNEL(eigh_large_c64, float2, float)
EL_KERNEL(eigh_large_c128, double2, double)
