// Where a trajectory sample's taps start on one axis of the oversampled grid, and Pipe-Menon's
// complex taps, for every module that spreads or gathers samples (nufft/kernels.cu, nufft/dcf.cu,
// subject/sim_nufft.cu); kernels/nufft/{plan,dcf}.rs are the host's. Needs fconst.cuh.

// The coordinate `k` in [-pi, pi] in cells of the grid axis `big_k`.
__device__ __forceinline__ double tap_coord(double k, unsigned big_k) {
    return __ddiv_rn(__dmul_rn(k, (double)big_k), 6.283185307179586);
}
// The first of the `j` cells under the window centred on `u`, before wrapping.
__device__ __forceinline__ double tap_first(double u, unsigned j) {
    return __dadd_rn(floor(__dsub_rn(u, (double)j / 2.0)), 1.0);
}
// `t[q] = w[q] exp(i phi (u - first - q))`, phi = pi / big_k on an even image side, else 0.
// CUDA's sincos has the bits of its cos and sin (tests/test_nufft_pm_taps_cuda.py) for one
// range reduction instead of two.
__device__ void pm_taps(float k, unsigned big_k, unsigned j, unsigned even, const float* w,
                        float2* t) {
    double u = tap_coord((double)k, big_k), first = tap_first(u, j);
    double phi = even ? RT_PI_D / (double)big_k : 0.0;
    for (unsigned q = 0; q < j; ++q) {
        double p = __dmul_rn(phi, __dsub_rn(__dsub_rn(u, first), (double)q));
        double sn, cs;
        sincos(p, &sn, &cs);
        t[q] = make_float2(__fmul_rn(w[q], (float)cs), __fmul_rn(w[q], (float)sn));
    }
}
