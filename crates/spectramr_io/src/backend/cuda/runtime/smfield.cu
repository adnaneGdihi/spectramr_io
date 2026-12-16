// ---- smooth_field's per-mode terms (smooth.rs), shared by degrade/offres.cu and phys/field.cu ----
// A mode reads 4 uniforms q[0..4]: fx = (2 q[2] - 1) maxc, fy = (2 q[1] - 1) maxc, phi = 2 pi q[3].
// Its cosine is cos(pi fx x) cos(pi fy y + phi) - sin(..) sin(..) by float64 angle addition through
// rt_sincos_d, rounded once to float32. Needs DM, DA, DS from rng.cu and rt_sincos_d from sincos.cu.
#ifndef SM_PI_D
#define SM_PI_D ((double)3.14159265358979323846f)  // float32 pi widened to double
#endif
__device__ __forceinline__ void sm_col_term(const float* q, float maxc, double x, double* sn,
                                            double* cs) {
    float fx = __fmul_rn(__fsub_rn(__fmul_rn(2.0f, q[2]), 1.0f), maxc);
    rt_sincos_d(DM(SM_PI_D, DM((double)fx, x)), sn, cs);
}

__device__ __forceinline__ void sm_row_term(const float* q, float maxc, double y, double* sn,
                                            double* cs) {
    float fy = __fmul_rn(__fsub_rn(__fmul_rn(2.0f, q[1]), 1.0f), maxc);
    float ph = __fmul_rn((float)6.283185307179586, q[3]);
    rt_sincos_d(DA(DM(SM_PI_D, DM((double)fy, y)), (double)ph), sn, cs);
}

// f32(ca cb - sa sb): column term (sa, ca), row term (sb, cb).
__device__ __forceinline__ float sm_mode(double sa, double ca, double sb, double cb) {
    return (float)DS(DM(ca, cb), DM(sa, sb));
}
