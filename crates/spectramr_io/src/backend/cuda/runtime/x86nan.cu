// x86 SSE/AVX NaN results on the device, so a NaN the host writes is the NaN the device writes,
// byte for byte. CUDA returns its canonical 0x7fffffff (0x7fffffffffffffff) for every NaN;
// x86 returns the first NaN operand, quieted, else the second, and an invalid operation
// (inf - inf, 0 * inf) gives the default NaN 0xffc00000 (0xfff8000000000000). Each op takes its
// operands in the host's source order; the fast path is one compare on the result.
__device__ __forceinline__ float xn_pick(float r, float a, float b) {
    if (!isnan(r)) return r;
    if (isnan(a)) return __int_as_float(__float_as_int(a) | 0x00400000);
    if (isnan(b)) return __int_as_float(__float_as_int(b) | 0x00400000);
    return __int_as_float((int)0xffc00000u);
}
__device__ __forceinline__ double xn_pick(double r, double a, double b) {
    if (!isnan(r)) return r;
    const long long q = 0x0008000000000000ll;
    if (isnan(a)) return __longlong_as_double(__double_as_longlong(a) | q);
    if (isnan(b)) return __longlong_as_double(__double_as_longlong(b) | q);
    return __longlong_as_double((long long)0xfff8000000000000ull);
}
template <typename R> __device__ __forceinline__ R xn_add(R a, R b) { return xn_pick(a + b, a, b); }
template <typename R> __device__ __forceinline__ R xn_sub(R a, R b) { return xn_pick(a - b, a, b); }
template <typename R> __device__ __forceinline__ R xn_mul(R a, R b) { return xn_pick(a * b, a, b); }
template <typename R> __device__ __forceinline__ R xn_div(R a, R b) { return xn_pick(a / b, a, b); }
// sqrt of a NaN keeps it (quieted); of a negative it is the default NaN.
template <typename R> __device__ __forceinline__ R xn_sqrt(R a) { return xn_pick(sqrt(a), a, a); }
