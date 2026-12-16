// ESPIRiT calibration helpers (espirit.cu): the module's ESPIRiT constants, the `ec-profile`
// phase stamps, and inverse iteration over a block with classical Gram-Schmidt.
#define EC_FULL_MAX 4
// Calibration sizes n = k^2 C whose inverse-iteration state fits in static shared memory.
#define EC_SHARED_N 896
// ec_calib's block: the projections and the element updates are spread over it.
#define EC_CALIB_THREADS 512
// Vectors whose factorisation of T - lam is batched across the block at a time.
#define EC_LU_CHUNK 64

// The `ec-profile` diagnostic build (#define EC_PROFILE): thread 0 of each ec_calib block adds
// clock64 deltas per phase to prof[mat * 8 + phase]; compiled out otherwise.
#ifdef EC_PROFILE
__shared__ unsigned long long* ec_pp;
__shared__ long long ec_t;
#define EC_START(p) do { if (threadIdx.x == 0) { ec_pp = (p) + blockIdx.x * 8; ec_t = clock64(); } } while (0)
#define EC_MARK(k) do { if (threadIdx.x == 0) { long long nw_ = clock64(); ec_pp[k] += (unsigned long long)(nw_ - ec_t); ec_t = nw_; } } while (0)
#define EC_PROF_ARG , unsigned long long* ec_prof
#else
#define EC_START(p) do {} while (0)
#define EC_MARK(k) do {} while (0)
#define EC_PROF_ARG
#endif

// Classical Gram-Schmidt of z against the np rows of prev: every projection from the same z, a
// warp per row (lanes stride the row, so reads coalesce; the 32 partial sums fold by a fixed xor
// tree), then a thread per element subtracts them in row order. The fold order differs from the
// host's serial sum, so the maps agree with the host to ulps, not bitwise (owner ruling 2026-12-14).
__device__ void ec_orth(double* z, const double* prev, int np, int n, double* p) {
    int tid = threadIdx.x, nt = blockDim.x;
    int lane = tid & 31;
    for (int r = tid >> 5; r < np; r += nt >> 5) {
        const double* q = prev + (u64)r * n;
        double s = LA_NZ;
        for (int i = lane; i < n; i += 32) s += q[i] * z[i];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) p[r] = s;
    }
    __syncthreads();
    for (int i = tid; i < n; i += nt) {
        double x = z[i];
        for (int r = 0; r < np; ++r) x -= p[r] * prev[(u64)r * n + i];
        z[i] = x;
    }
    __syncthreads();
}

// z over its largest magnitude (unit: over its norm), as eg_inv_scale: the max is folded across
// the block (exact in any order), the norm stays a serial sum on thread 0.
__device__ void ec_scale(double* z, int n, bool unit) {
    __shared__ double part[32];
    int tid = threadIdx.x, nt = blockDim.x;
    double m = 0.0;
    if (unit) {
        if (tid == 0) {
            m = LA_NZ;
            for (int i = 0; i < n; ++i) m += z[i] * z[i];
            part[0] = __dsqrt_rn(m);
        }
    } else {
        for (int i = tid; i < n; i += nt) m = fmax(m, fabs(z[i]));
        for (int o = 16; o > 0; o >>= 1) m = fmax(m, __shfl_down_sync(0xffffffffu, m, o));
        if ((tid & 31) == 0) part[tid >> 5] = m;
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < (nt + 31) / 32; ++w) m = fmax(m, part[w]);
            part[0] = m;
        }
    }
    __syncthreads();
    m = part[0];
    if (m > 0.0) for (int i = tid; i < n; i += nt) z[i] /= m;
    __syncthreads();
}

// inverse_iteration of a factored vector (t) against the np earlier ones, over the block: the
// solves on thread 0, the orthogonalisations and scalings block-wide.
__device__ void ec_inverse(const EgTop& t, int n, const double* prev, int np, double* p) {
    bool lead = threadIdx.x == 0;
    ec_orth(t.z, prev, np, n, p);
    EC_MARK(3);
    for (int it = 0; it < 3; ++it) {
        if (lead) eg_inv_solve(t, n, 1);
        __syncthreads();
        EC_MARK(2);
        ec_orth(t.z, prev, np, n, p);
        ec_orth(t.z, prev, np, n, p);
        EC_MARK(3);
        ec_scale(t.z, n, false);
        EC_MARK(4);
    }
    ec_scale(t.z, n, true);
    EC_MARK(4);
}

