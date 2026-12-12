// rt_sincos: kernels/math/sincos.rs::sincos_f32 on the device, the same float64 operations in
// the same order (fdlibm's three-part pi/2 reduction, __kernel_sin / __kernel_cos, one rounding
// to float32), so the host and the device agree bitwise below |x| = 2^19. Needs fconst.cuh.
__device__ __forceinline__ double rt_ksin(double r) {
    double z = __dmul_rn(r, r), v = __dmul_rn(z, r);
    double p = __dadd_rn(-2.5050760253406863e-8, __dmul_rn(z, 1.58969099521155e-10));
    p = __dadd_rn(2.7557313707070068e-6, __dmul_rn(z, p));
    p = __dadd_rn(-0.0001984126982985795, __dmul_rn(z, p));
    p = __dadd_rn(0.00833333333332249, __dmul_rn(z, p));
    return __dadd_rn(r, __dmul_rn(v, __dadd_rn(-0.16666666666666632, __dmul_rn(z, p))));
}

__device__ __forceinline__ double rt_kcos(double r) {
    double z = __dmul_rn(r, r);
    double p = __dadd_rn(2.087572321298175e-9, __dmul_rn(z, -1.1359647557788195e-11));
    p = __dadd_rn(-2.7557314351390663e-7, __dmul_rn(z, p));
    p = __dadd_rn(2.480158728947673e-5, __dmul_rn(z, p));
    p = __dadd_rn(-0.001388888888887411, __dmul_rn(z, p));
    p = __dmul_rn(z, __dadd_rn(0.0416666666666666, __dmul_rn(z, p)));
    double hz = __dmul_rn(0.5, z), w = __dsub_rn(1.0, hz);
    return __dadd_rn(w, __dadd_rn(__dsub_rn(__dsub_rn(1.0, w), hz), __dmul_rn(z, p)));
}

__device__ __forceinline__ void rt_sincos(float x, float* s, float* c) {
    if (isnan(x) || isinf(x)) {
        *s = RT_NAN_F;
        *c = RT_NAN_F;
        return;
    }
    if (x == 0.0f) {
        *s = x;
        *c = 1.0f;
        return;
    }
    double d = (double)x;
    if (fabsf(x) >= 524288.0f) {
        *s = __double2float_rn(sin(d));
        *c = __double2float_rn(cos(d));
        return;
    }
    double k = rint(__dmul_rn(d, 0.6366197723675814));
    double r = __dsub_rn(__dsub_rn(__dsub_rn(d, __dmul_rn(k, __longlong_as_double(0x3ff921fb54400000ll))),
                                   __dmul_rn(k, 6.077100506303966e-11)),
                         __dmul_rn(k, 2.0222662487959506e-21));
    double a = rt_ksin(r), b = rt_kcos(r);
    int n = (int)((long long)k & 3);
    double sv = n == 0 ? a : n == 1 ? b : n == 2 ? -a : -b;
    double cv = n == 0 ? b : n == 1 ? -a : n == 2 ? -b : a;
    *s = __double2float_rn(sv);
    *c = __double2float_rn(cv);
}
