// ESPIRiT calibration, part 1: the Gram load and the Householder reduction of eg_tridiag spread
// over the whole grid, one launch per phase of each step k (ec_td_*), so a single mat fills the
// device instead of one block. Every value is computed exactly as the host computes it: the
// serial folds (r2, the row products, up) stay serial on one thread each, and only independent
// elements are spread. Per mat the scratch is ec_calib's: b = s, hv = s + n^2, u = s + 3 n^2,
// p = u + n (complex); e = f + n^2, hb = e + n (real). keep[mat] < 0 marks a non-finite Gram.

#define EC_TD_THREADS 256

__device__ __forceinline__ double2* ec_s(double2* scratch, u64 ms, unsigned u) {
    u64 nn = (u64)u * u;
    return scratch + ms * (3 * nn + 2 * u);
}

__device__ __forceinline__ double* ec_f(double* rs, u64 ms, unsigned u) {
    u64 nn = (u64)u * u;
    return rs + ms * (nn + (10 + 6 * EC_LU_CHUNK) * (u64)u);
}

// b = the Gram's lower triangle mirrored, imaginary diagonal zeroed; one thread per element.
extern "C" __global__ void ec_td_load(const double2* g, double2* scratch, unsigned u, u64 mats,
                                      unsigned D, int* status, int* keep) {
    u64 nn = (u64)u * u, t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mats * nn) return;
    u64 ms = t / nn, e = t % nn;
    u64 i = e / u, j = e % u;
    if (j > i) return;
    double2 x = g[ms * nn + e];
    if (!cfinite(x)) {
        atomicMax(&status[ms / D], EG_NONFINITE);
        atomicExch(&keep[ms], -1);
        return;
    }
    double2* b = ec_s(scratch, ms, u);
    if (i == j) {
        b[i * u + i] = make_double2(x.x, 0.0);
    } else {
        b[i * u + j] = x;
        b[j * u + i] = cconj(x);
    }
}

// Step k, phase 1, a block per mat: scale = max |b[i, k]| (an exact max in any order), then on
// thread 0 the host's serial r2 and the reflector u; sh[mat] = {scale, beta, r, phi}.
extern "C" __global__ void __launch_bounds__(EC_TD_THREADS)
ec_td_house(double2* scratch, double* rs, double* sh, const int* keep, unsigned u, unsigned kk) {
    int k = (int)kk;
    __shared__ double part[EC_TD_THREADS / 32];
    u64 ms = blockIdx.x;
    if (keep[ms] < 0) return;
    int n = (int)u, m = n - k - 1, tid = threadIdx.x;
    double2 *b = ec_s(scratch, ms, u), *uv = b + 3 * (u64)u * u;
    double* hb = ec_f(rs, ms, u) + (u64)u * u + u;
    double* o = sh + ms * 8;
    double mx = 0.0;
    for (int i = k + 1 + tid; i < n; i += EC_TD_THREADS) mx = fmax(mx, cabs64(b[i * n + k]));
    for (int w = 16; w > 0; w >>= 1) mx = fmax(mx, __shfl_down_sync(0xffffffffu, mx, w));
    if ((tid & 31) == 0) part[tid >> 5] = mx;
    for (int t = tid; t < m; t += EC_TD_THREADS) uv[t] = b[(k + 1 + t) * n + k];
    __syncthreads();
    if (tid != 0) return;
    for (int w = 1; w < EC_TD_THREADS / 32; ++w) mx = fmax(mx, part[w]);
    o[0] = mx;
    if (mx == 0.0) {
        hb[k] = 0.0;
        return;
    }
    double r2 = 0.0;
    for (int t = 0; t < m; ++t) r2 += cnorm(cdivr(uv[t], mx));
    double r = mx * __dsqrt_rn(r2);
    double2 alpha = uv[0];
    double aa = cabs64(alpha);
    double2 phi = aa > 0.0 ? cdivr(alpha, aa) : cone();
    uv[0] = cadd(alpha, cs(phi, r));
    o[1] = 1.0 / (r * (r + aa));
    o[2] = r;
    o[3] = phi.x;
    o[4] = phi.y;
}

// Phase 2, a thread per (mat, row): p[i] = beta * sum_j b[k+1+i, k+1+j] u[j], j in order.
extern "C" __global__ void ec_td_matvec(double2* scratch, const double* sh, const int* keep,
                                        unsigned u, unsigned kk, u64 mats) {
    int k = (int)kk;
    int n = (int)u, m = n - k - 1;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mats * m) return;
    u64 ms = t / m;
    int i = (int)(t % m);
    if (keep[ms] < 0 || sh[ms * 8] == 0.0) return;
    double2 *b = ec_s(scratch, ms, u), *uv = b + 3 * (u64)u * u;
    const double2* row = b + (u64)(k + 1 + i) * n + k + 1;
    double2 acc = cz();
    for (int j = 0; j < m; ++j) acc = cadd(acc, cmul(row[j], uv[j]));
    uv[u + i] = sc(sh[ms * 8 + 1], acc);
}

// Phase 3, a thread per mat: h = beta / 2 * sum_i Re(conj(u_i) p_i), i in order, into sh[5].
extern "C" __global__ void ec_td_up(double2* scratch, double* sh, const int* keep, unsigned u,
                                    unsigned kk, u64 mats) {
    int k = (int)kk;
    u64 ms = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (ms >= mats || keep[ms] < 0 || sh[ms * 8] == 0.0) return;
    int m = (int)u - k - 1;
    const double2* uv = ec_s(scratch, ms, u) + 3 * (u64)u * u;
    double up = LA_NZ;
    for (int i = 0; i < m; ++i) up += cmul(cconj(uv[i]), uv[u + i]).x;
    sh[ms * 8 + 5] = 0.5 * sh[ms * 8 + 1] * up;
}

// Phase 4, a thread per (mat, slot): the rank-2 update of the trailing block with
// p' = p - h u recomputed per use (the same bits the host's stored p' has), then the reflector
// into hv, the subdiagonal pair and hb[k], and the zeroed column and row k.
extern "C" __global__ void ec_td_update(double2* scratch, double* rs, const double* sh,
                                        const int* keep, unsigned u, unsigned kk, u64 mats) {
    int k = (int)kk;
    int n = (int)u, m = n - k - 1;
    u64 per = (u64)m * m + 2 * (u64)m, t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mats * per) return;
    u64 ms = t / per, e = t % per;
    const double* o = sh + ms * 8;
    if (keep[ms] < 0 || o[0] == 0.0) return;
    double2 *b = ec_s(scratch, ms, u), *uv = b + 3 * (u64)u * u, *p = uv + u;
    double h = o[5];
    if (e < (u64)m * m) {
        int i = (int)(e / m), j = (int)(e % m);
        double2 pi = csub(p[i], sc(h, uv[i])), pj = csub(p[j], sc(h, uv[j]));
        double2* x = &b[(u64)(k + 1 + i) * n + k + 1 + j];
        *x = csub(*x, cadd(cmul(uv[i], cconj(pj)), cmul(pi, cconj(uv[j]))));
        return;
    }
    e -= (u64)m * m;
    if (e < (u64)m) {
        b[(u64)u * u + (u64)k * n + e] = uv[e];
    } else if (e == (u64)m) {
        double2 nr = cs(cneg(make_double2(o[3], o[4])), o[2]);
        b[(u64)(k + 1) * n + k] = nr;
        b[(u64)k * n + k + 1] = cconj(nr);
        ec_f(rs, ms, u)[(u64)u * u + u + k] = o[1];
    } else {
        int i = k + 2 + (int)(e - m - 1);
        if (i < n) {
            b[(u64)i * n + k] = cz();
            b[(u64)k * n + i] = cz();
        }
    }
}
