// The device twin of kernels/math/acos.rs (libm's FreeBSD e_acosf.c / e_acos.c): the same IEEE
// operations in the same order, so bitwise the host under -fmad=false and correct sqrt.

__device__ __forceinline__ float rt_acos_r(float z) {
    float p = z * (1.6666586697e-01f + z * (-4.2743422091e-02f + z * -8.6563630030e-03f));
    float q = 1.0f + z * -7.0662963390e-01f;
    return p / q;
}

__device__ float rt_acosf(float x) {
    const float hi = 1.5707962513e+00f, lo = 7.5497894159e-08f;
    const float tiny = __int_as_float(0x03800000);
    unsigned hx = __float_as_uint(x), ix = hx & 0x7fffffffu;
    if (ix >= 0x3f800000u) {
        if (ix == 0x3f800000u) return (hx >> 31) ? 2.0f * hi + tiny : 0.0f;
        return 0.0f / (x - x);
    }
    if (ix < 0x3f000000u) {
        if (ix <= 0x32800000u) return hi + tiny;
        return hi - (x - (lo - x * rt_acos_r(x * x)));
    }
    if (hx >> 31) {
        float z = (1.0f + x) * 0.5f, s = sqrtf(z);
        float w = rt_acos_r(z) * s - lo;
        return 2.0f * (hi - (s + w));
    }
    float z = (1.0f - x) * 0.5f, s = sqrtf(z);
    float df = __uint_as_float(__float_as_uint(s) & 0xfffff000u);
    float c = (z - df * df) / (s + df);
    return 2.0f * (df + (rt_acos_r(z) * s + c));
}

__device__ __forceinline__ double rt_acos_rd(double z) {
    double p = z * (1.66666666666666657415e-01 + z * (-3.25565818622400915405e-01 +
               z * (2.01212532134862925881e-01 + z * (-4.00555345006794114027e-02 +
               z * (7.91534994289814532176e-04 + z * 3.47933107596021167570e-05)))));
    double q = 1.0 + z * (-2.40339491173441421878e+00 + z * (2.02094576023350569471e+00 +
               z * (-6.88283971605453293030e-01 + z * 7.70381505559019352791e-02)));
    return p / q;
}

__device__ double rt_acos(double x) {
    const double hi = 1.57079632679489655800e+00, lo = 6.12323399573676603587e-17;
    const double tiny = __longlong_as_double(0x3870000000000000LL);
    unsigned long long bits = (unsigned long long)__double_as_longlong(x);
    unsigned hx = (unsigned)(bits >> 32), ix = hx & 0x7fffffffu, lx = (unsigned)bits;
    if (ix >= 0x3ff00000u) {
        if (((ix - 0x3ff00000u) | lx) == 0) return (hx >> 31) ? 2.0 * hi + tiny : 0.0;
        return 0.0 / (x - x);
    }
    if (ix < 0x3fe00000u) {
        if (ix <= 0x3c600000u) return hi + tiny;
        return hi - (x - (lo - x * rt_acos_rd(x * x)));
    }
    if (hx >> 31) {
        double z = (1.0 + x) * 0.5, s = sqrt(z);
        double w = rt_acos_rd(z) * s - lo;
        return 2.0 * (hi - (s + w));
    }
    double z = (1.0 - x) * 0.5, s = sqrt(z);
    double df = __longlong_as_double((long long)((unsigned long long)__double_as_longlong(s) &
                                                 0xffffffff00000000ULL));
    double c = (z - df * df) / (s + df);
    return 2.0 * (df + (rt_acos_rd(z) * s + c));
}
