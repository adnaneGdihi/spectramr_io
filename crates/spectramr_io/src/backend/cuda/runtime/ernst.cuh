// `Ernst::mxy(rho, t1, t2)` of degrade/field_contrast.rs, e = (r1, r2, sin, cos, -tr, -te); needs
// exp_f32.
__device__ __forceinline__ float ernst_lo(float v, float lo) { return v < lo ? lo : v; }
__device__ __forceinline__ float ernst_mxy(float rho, float t1, float t2, const float* e) {
    float a = ernst_lo(__fmul_rn(t1, e[0]), 1e-3f), b = ernst_lo(__fmul_rn(t2, e[1]), 1e-3f);
    float e1 = exp_f32(__fmul_rn(__fdiv_rn(1.0f, a), e[4]));
    float e2 = exp_f32(__fmul_rn(__fdiv_rn(1.0f, b), e[5]));
    float num = __fmul_rn(__fmul_rn(rho, e[2]), __fsub_rn(1.0f, e1));
    float den = ernst_lo(__fsub_rn(1.0f, __fmul_rn(e[3], e1)), 1e-8f);
    return __fmul_rn(__fdiv_rn(num, den), e2);
}
