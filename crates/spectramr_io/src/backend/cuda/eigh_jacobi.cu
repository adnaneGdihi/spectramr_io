// Batched Hermitian eigendecomposition of small matrices (n <= 32), torch.linalg.eigh's contract:
// the lower triangle is read (UPLO='L', the diagonal's imaginary part ignored), eigenvalues come
// back ascending, eigenvectors as columns. One group of NMAX lanes per matrix (NMAX = 4, 8, 16,
// 32, the smallest that holds n), GROUPS groups per block; the matrix and the accumulated
// rotations live in shared memory. Parallel cyclic Jacobi: each round applies the n/2 disjoint
// rotations of a round-robin pairing at once (A <- J^H A J, Q <- Q J), a sweep is n - 1 rounds,
// and a sweep that rotates nothing ends the loop. Arithmetic is in the input's precision.
//
// Rotation of the pair (p, q): with a_pq = |a_pq| e^{i phi}, the real Jacobi angle of
// [[a_pp, |a_pq|], [|a_pq|, a_qq]] (theta = (a_qq - a_pp) / 2|a_pq|, t = sgn / (|theta| +
// sqrt(theta^2 + 1)), c = 1 / sqrt(t^2 + 1)) conjugated by diag(1, e^{-i phi}), so
// J = [[c, s], [-conj(s), c]] with s = t c a_pq / |a_pq|, and the new diagonal is a_pp - t|a_pq|,
// a_qq + t|a_pq|. A pair is skipped when |a_pq| <= eps sqrt|a_pp| sqrt|a_qq| or |a_pq| <=
// eps ||A||_F / 64, below LAPACK's backward error.
//
// Phase convention (the wrapper's on both backends): in every eigenvector the component of
// largest magnitude (the first on ties) is real and positive. Ties among eigenvalues keep index
// order. A matrix with a non-finite entry, or one that does not converge in max_sweeps, yields NaN eigenvalues
// and eigenvectors (no host check).

template <typename T> struct Cx;
template <> struct Cx<float> {
    typedef float2 V;
    static __device__ __forceinline__ float2 mk(float a, float b) { return make_float2(a, b); }
    static __device__ __forceinline__ float sq(float x) { return sqrtf(x); }
    static __device__ __forceinline__ float ab(float x) { return fabsf(x); }
    static __device__ __forceinline__ float eps() { return __int_as_float(0x34000000); }  // 2^-23
    static __device__ __forceinline__ float big() { return 1e18f; }
    static __device__ __forceinline__ float nan() { return RT_NAN_F; }
};
template <> struct Cx<double> {
    typedef double2 V;
    static __device__ __forceinline__ double2 mk(double a, double b) { return make_double2(a, b); }
    static __device__ __forceinline__ double sq(double x) { return sqrt(x); }
    static __device__ __forceinline__ double ab(double x) { return fabs(x); }
    static __device__ __forceinline__ double eps() {
        return __longlong_as_double(0x3cb0000000000000ll);  // 2^-52
    }
    static __device__ __forceinline__ double big() { return 1e150; }
    static __device__ __forceinline__ double nan() { return RT_NAN_D; }
};

// Round r of the round-robin pairing of m (even) indices: pair 0 is (m - 1, r), pair k > 0 is
// ((r + k) mod (m - 1), (r + m - 1 - k) mod (m - 1)); every pair meets once in m - 1 rounds.
__device__ __forceinline__ void eg_pair(int m, int r, int k, int* p, int* q) {
    if (k == 0) {
        *p = m - 1;
        *q = r;
    } else {
        *p = (r + k) % (m - 1);
        *q = (r + m - 1 - k) % (m - 1);
    }
}

template <typename T, int NMAX, int GROUPS>
__device__ __forceinline__ void eigh_body(const typename Cx<T>::V* __restrict__ a,
                                          T* __restrict__ w, typename Cx<T>::V* __restrict__ vout,
                                          unsigned long long batch, int n, int max_sweeps) {
    typedef Cx<T> C;
    typedef typename C::V V;
    const int LD = NMAX + 1, HALF = NMAX / 2;
    __shared__ V sA[GROUPS][NMAX * (NMAX + 1)];
    __shared__ V sQ[GROUPS][NMAX * (NMAX + 1)];
    __shared__ T sC[GROUPS][HALF];
    __shared__ V sS[GROUPS][HALF];
    const int grp = threadIdx.x / NMAX, lane = threadIdx.x % NMAX;
    const unsigned mask = NMAX == 32 ? 0xffffffffu
                                     : ((1u << NMAX) - 1u) << ((threadIdx.x % 32) / NMAX * NMAX);
    V* A = sA[grp];
    V* Q = sQ[grp];
    const int m = n + (n & 1), half = m / 2;
    const T eps = C::eps();
    for (unsigned long long b = (unsigned long long)blockIdx.x * GROUPS + grp; b < batch;
         b += (unsigned long long)gridDim.x * GROUPS) {
        const V* src = a + b * (unsigned long long)(n * n);
        T fro = 0;
        for (int it = lane; it < n * n; it += NMAX) {
            const int i = it / n, j = it % n;
            V x = src[i >= j ? it : j * n + i];
            x = i > j ? x : (i < j ? C::mk(x.x, -x.y) : C::mk(x.x, (T)0));
            A[i * LD + j] = x;
            Q[i * LD + j] = C::mk(i == j ? (T)1 : (T)0, (T)0);
            fro += x.x * x.x + x.y * x.y;
        }
        for (int off = NMAX / 2; off > 0; off >>= 1) fro += __shfl_xor_sync(mask, fro, off);
        const bool finite = fro - fro == (T)0;
        __syncwarp(mask);
        bool converged = false;
        if (finite) {
            const T floor_ = eps * C::sq(fro) * (T)0.015625;
            for (int sweep = 0; sweep < max_sweeps; ++sweep) {
                int rotated = 0;
                for (int r = 0; r < m - 1; ++r) {
                    T dp = 0, dq = 0;
                    int mine = 0;
                    if (lane < half) {
                        int p, q;
                        eg_pair(m, r, lane, &p, &q);
                        T c = 1;
                        V s = C::mk(0, 0);
                        if (p < n && q < n) {
                            const T app = A[p * LD + p].x, aqq = A[q * LD + q].x;
                            const V apq = A[p * LD + q];
                            const T mag = C::sq(apq.x * apq.x + apq.y * apq.y);
                            if (mag > eps * C::sq(C::ab(app)) * C::sq(C::ab(aqq)) && mag > floor_) {
                                const T theta = (aqq - app) / (mag + mag);
                                const T at = C::ab(theta);
                                T t = at > C::big() ? (T)0.5 / at : (T)1 / (at + C::sq(at * at + 1));
                                t = theta < 0 ? -t : t;
                                c = (T)1 / C::sq(t * t + 1);
                                const T sr = t * c / mag;
                                s = C::mk(sr * apq.x, sr * apq.y);
                                dp = app - t * mag;
                                dq = aqq + t * mag;
                                mine = 1;
                            }
                        }
                        sC[grp][lane] = c;
                        sS[grp][lane] = s;
                    }
                    rotated |= mine;
                    if (!__any_sync(mask, mine)) continue;
                    __syncwarp(mask);
                    // A <- A J and Q <- Q J: columns p and q of every row.
                    for (int it = lane; it < half * n; it += NMAX) {
                        const int k = it / n, row = it % n;
                        const T c = sC[grp][k];
                        const V s = sS[grp][k];
                        if (c == (T)1 && s.x == (T)0 && s.y == (T)0) continue;
                        int p, q;
                        eg_pair(m, r, k, &p, &q);
                        V x = A[row * LD + p], y = A[row * LD + q];
                        A[row * LD + p] = C::mk(c * x.x - (s.x * y.x + s.y * y.y),
                                                c * x.y - (s.x * y.y - s.y * y.x));
                        A[row * LD + q] = C::mk(s.x * x.x - s.y * x.y + c * y.x,
                                                s.x * x.y + s.y * x.x + c * y.y);
                        x = Q[row * LD + p];
                        y = Q[row * LD + q];
                        Q[row * LD + p] = C::mk(c * x.x - (s.x * y.x + s.y * y.y),
                                                c * x.y - (s.x * y.y - s.y * y.x));
                        Q[row * LD + q] = C::mk(s.x * x.x - s.y * x.y + c * y.x,
                                                s.x * x.y + s.y * x.x + c * y.y);
                    }
                    __syncwarp(mask);
                    // A <- J^H A: rows p and q of every column.
                    for (int it = lane; it < half * n; it += NMAX) {
                        const int k = it / n, col = it % n;
                        const T c = sC[grp][k];
                        const V s = sS[grp][k];
                        if (c == (T)1 && s.x == (T)0 && s.y == (T)0) continue;
                        int p, q;
                        eg_pair(m, r, k, &p, &q);
                        const V x = A[p * LD + col], y = A[q * LD + col];
                        A[p * LD + col] = C::mk(c * x.x - (s.x * y.x - s.y * y.y),
                                                c * x.y - (s.x * y.y + s.y * y.x));
                        A[q * LD + col] = C::mk(s.x * x.x + s.y * x.y + c * y.x,
                                                s.x * x.y - s.y * x.x + c * y.y);
                    }
                    __syncwarp(mask);
                    // The pivot block takes its exact values.
                    if (mine) {
                        int p, q;
                        eg_pair(m, r, lane, &p, &q);
                        A[p * LD + p] = C::mk(dp, 0);
                        A[q * LD + q] = C::mk(dq, 0);
                        A[p * LD + q] = C::mk(0, 0);
                        A[q * LD + p] = C::mk(0, 0);
                    }
                    __syncwarp(mask);
                }
                if (!__any_sync(mask, rotated)) {
                    converged = true;
                    break;
                }
            }
        }
        if (lane < n) {
            const int j = lane;
            const T d = A[j * LD + j].x;
            int rank = j;
            if (converged) {
                rank = 0;
                for (int i = 0; i < n; ++i) {
                    const T di = A[i * LD + i].x;
                    rank += (di < d) || (di == d && i < j);
                }
            }
            int ref = 0;
            T best = -1;
            for (int r = 0; r < n; ++r) {
                const V z = Q[r * LD + j];
                const T m2 = z.x * z.x + z.y * z.y;
                if (m2 > best) {
                    best = m2;
                    ref = r;
                }
            }
            const V z = Q[ref * LD + j];
            const T mz = C::sq(best);
            const T px = mz > 0 ? z.x / mz : (T)1, py = mz > 0 ? -z.y / mz : (T)0;
            T* wb = w + b * (unsigned long long)n;
            V* vb = vout + b * (unsigned long long)(n * n);
            wb[rank] = converged ? d : C::nan();
            for (int r = 0; r < n; ++r) {
                const V e = Q[r * LD + j];
                V o = r == ref ? C::mk(mz, 0) : C::mk(e.x * px - e.y * py, e.x * py + e.y * px);
                vb[r * n + rank] = converged ? o : C::mk(C::nan(), C::nan());
            }
        }
        __syncwarp(mask);
    }
}

// eigh_<c64|c128>_<NMAX>(a, w, v, batch, n, max_sweeps): a and v (batch, n, n) complex, w
// (batch, n) real, n <= NMAX; launched with NMAX * GROUPS threads per block, grid-stride over
// the batch in groups.
#define EIGH(NAME, T, V, NMAX, GROUPS)                                                           \
extern "C" __global__ void __launch_bounds__(NMAX * GROUPS) NAME(                                \
    const V* __restrict__ a, T* __restrict__ w, V* __restrict__ v, unsigned long long batch,     \
    unsigned int n, unsigned int max_sweeps) {                                                   \
    eigh_body<T, NMAX, GROUPS>(a, w, v, batch, (int)n, (int)max_sweeps);                         \
}

EIGH(eigh_c64_4, float, float2, 4, 64)
EIGH(eigh_c64_8, float, float2, 8, 32)
EIGH(eigh_c64_16, float, float2, 16, 8)
EIGH(eigh_c64_32, float, float2, 32, 2)
EIGH(eigh_c128_4, double, double2, 4, 32)
EIGH(eigh_c128_8, double, double2, 8, 16)
EIGH(eigh_c128_16, double, double2, 16, 4)
EIGH(eigh_c128_32, double, double2, 32, 1)
