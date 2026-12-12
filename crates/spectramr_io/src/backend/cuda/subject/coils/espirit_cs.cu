// ESPIRiT calibration through cuSOLVER (the `ec-cusolver` measurement build): ec_cs_load packs
// each Gram's lower triangle column-major (complex128, or complex64 when f32) for heevd/heevj,
// and ec_cs_proj keeps the eigenvalues at or above eg_keep_threshold and writes ec_calib's
// projector and correlation from the solver's eigenvectors. The projector is phase-invariant,
// so the solver's eigenvector phases never reach the maps.

// One block per mat. A non-finite Gram sets the item's status and is replaced by I, so the
// solver never iterates on NaN.
extern "C" __global__ void ec_cs_load(const double2* g, void* a, int f32, unsigned u, unsigned D,
                                      int* status, u64 astride) {
    __shared__ int bad;
    u64 ms = blockIdx.x, nn = (u64)u * u;
    const double2* gm = g + ms * nn;
    double2* az = (double2*)a + ms * astride;
    float2* ac = (float2*)a + ms * astride;
    if (threadIdx.x == 0) bad = 0;
    __syncthreads();
    for (u64 e = threadIdx.x; e < nn; e += blockDim.x) {
        u64 i = e / u, j = e % u;
        double2 x = j <= i ? gm[e] : cz();
        if (j <= i && !cfinite(x)) bad = 1;
        if (i == j) x.y = 0.0;
        if (f32) ac[j * u + i] = make_float2((float)x.x, (float)x.y);
        else az[j * u + i] = x;
    }
    __syncthreads();
    if (!bad) return;
    if (threadIdx.x == 0) atomicMax(&status[ms / D], EG_NONFINITE);
    for (u64 e = threadIdx.x; e < nn; e += blockDim.x) {
        double v = e / u == e % u ? 1.0 : 0.0;
        if (f32) ac[e] = make_float2((float)v, 0.0f);
        else az[e] = make_double2(v, 0.0);
    }
}

__device__ __forceinline__ double2 ec_cs_vec(const void* a, int f32, u64 at) {
    if (f32) {
        float2 v = ((const float2*)a)[at];
        return make_double2((double)v.x, (double)v.y);
    }
    return ((const double2*)a)[at];
}

// One block per mat: keep = #(lam >= threshold), at least 1; gm = sum over the kept columns of
// v v^H (smallest kept first, as ec_calib); then ec_corr. info != 0 is EG_QL for the item.
extern "C" __global__ void __launch_bounds__(EC_CALIB_THREADS)
ec_cs_proj(double2* g, double2* r, const void* a, const void* w, int f32, unsigned c, unsigned k,
           double rel, unsigned D, int* status, int* keep_out, const int* info, u64 astride,
           u64 wstride) {
    __shared__ int keep;
    u64 ms = blockIdx.x;
    unsigned u = k * k * c;
    u64 nn = (u64)u * u;
    int n = (int)u;
    if (threadIdx.x == 0) {
        if (info[ms] != 0) atomicMax(&status[ms / D], EG_QL);
        const float* wf = (const float*)w + ms * wstride;
        const double* wd = (const double*)w + ms * wstride;
        double top = f32 ? (double)wf[n - 1] : wd[n - 1];
        double thr = eg_keep_threshold(rel, top, n);
        int above = 0;
        for (int i = 0; i < n; ++i) above += (f32 ? (double)wf[i] : wd[i]) >= thr;
        keep = max(above, 1);
        keep_out[ms] = keep;
    }
    __syncthreads();
    if (status[ms / D] != 0) return;
    double2* gm = g + ms * nn;
    u64 base = ms * astride;
    for (u64 e = threadIdx.x; e < nn; e += blockDim.x) {
        u64 i = e / u, j = e % u;
        double2 acc = cz();
        for (int q = keep - 1; q >= 0; --q) {
            u64 col = base + (u64)(n - 1 - q) * u;
            acc = cadd(acc, cmul(ec_cs_vec(a, f32, col + i), cconj(ec_cs_vec(a, f32, col + j))));
        }
        gm[e] = acc;
    }
    __syncthreads();
    ec_corr(gm, r, c, k, ms);
}
