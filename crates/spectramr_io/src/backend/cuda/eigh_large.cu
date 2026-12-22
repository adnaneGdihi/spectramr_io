// The Hermitian eigh for 32 < n, complex64 in and out, float64 inside: one block per matrix runs
// eb_run (eigh_blk.cu). The contract is eigh_jacobi.cu's: lower triangle read, w ascending, the
// component of largest magnitude of every eigenvector (the first on ties) real and positive (not
// eg_fix_phase's first-significant rule), NaN for a non-finite or unconverged matrix.
#define EL_THREADS 256

// eigh_large(a, w, v, scratch, first, n): block x solves matrix first + x in scratch slot x.
extern "C" __global__ void __launch_bounds__(EL_THREADS)
eigh_large(const float2* __restrict__ a, float* __restrict__ w, float2* __restrict__ vout,
           double2* scratch, u64 first, unsigned int size) {
    __shared__ int flag;
    int n = (int)size, tid = threadIdx.x, nt = blockDim.x;
    u64 b = first + blockIdx.x, nn = (u64)n * n;
    Eb eb = eb_make(scratch + blockIdx.x * eb_words(n), n, tid, nt);
    if (tid == 0) flag = 0;
    __syncthreads();
    if (!eb_load(eb, a + b * nn)) flag = 1;
    __syncthreads();
    int bad = flag ? EG_NONFINITE : eb_run(eb);
    float* wb = w + b * n;
    float2* vb = vout + b * nn;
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
        wb[j] = bad ? RT_NAN_F : (float)eb.w[j];
        for (int r = 0; r < n; ++r) {
            double2 o = r == ref ? make_double2(mz, 0.0) : cmul(eb.v[(u64)r * n + j], rot);
            vb[(u64)r * n + j] = bad ? make_float2(RT_NAN_F, RT_NAN_F) : make_float2((float)o.x, (float)o.y);
        }
    }
}
