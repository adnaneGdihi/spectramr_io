// complex64 helpers shared by the device modules, each in the host's (torch's or num_complex's)
// float32 order with explicit-rounding intrinsics, so no --fmad setting contracts them.

// torch's complex multiply by the real (m, 0): signed zeros and 0 * inf kept (`mul_real`).
__device__ __forceinline__ float2 mul_real(float2 z, float m) {
    return make_float2(__fsub_rn(__fmul_rn(z.x, m), __fmul_rn(z.y, 0.0f)),
                       __fadd_rn(__fmul_rn(z.x, 0.0f), __fmul_rn(z.y, m)));
}
__device__ __forceinline__ double2 mul_real(double2 z, double m) {
    return make_double2(__dsub_rn(__dmul_rn(z.x, m), __dmul_rn(z.y, 0.0)),
                        __dadd_rn(__dmul_rn(z.x, 0.0), __dmul_rn(z.y, m)));
}
// `a + b` as torch adds complex tensors (`add_alpha`).
__device__ __forceinline__ float2 add_alpha(float2 a, float2 b) {
    return make_float2(__fadd_rn(a.x, __fsub_rn(b.x, __fmul_rn(b.y, 0.0f))),
                       __fadd_rn(a.y, __fadd_rn(__fmul_rn(b.x, 0.0f), b.y)));
}
// num_complex's `a * b`.
__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(__fsub_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)),
                       __fadd_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x)));
}
// Each part times the real s (no cross terms).
__device__ __forceinline__ float2 scale2(float2 z, float s) {
    return make_float2(__fmul_rn(z.x, s), __fmul_rn(z.y, s));
}
// sqrt(u^2 + v^2) rounded at every step, the host's plain magnitude (Rician noise, a nonzero
// test); not hypot_cr, which is correctly rounded.
__device__ __forceinline__ float sqrt_sum_sq(float u, float v) {
    return __fsqrt_rn(__fadd_rn(__fmul_rn(u, u), __fmul_rn(v, v)));
}
