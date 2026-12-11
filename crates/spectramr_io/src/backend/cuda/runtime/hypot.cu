// The one device |z| of complex64, shared by every module that needs the host's magnitude.
// |z| correctly rounded, ties to even: kernels/math/exact.rs::hypotf's float64 candidate, and
// for a candidate too close to a midpoint the exact comparison of a^2 + b^2 (an exact two-sum
// of exact squares) against the square of each neighbouring midpoint (25 bits, so exact).
__device__ int cs_cmp(double hi, double lo, double m2) {
    if (hi != m2) return hi > m2 ? 1 : -1;
    return lo > 0.0 ? 1 : (lo < 0.0 ? -1 : 0);
}
__device__ float hypot_cr(float a, float b) {
    if (isinf(a) || isinf(b)) return __int_as_float(0x7f800000);
    if (isnan(a) || isnan(b)) return __int_as_float(0x7fc00000);
    double p = __dmul_rn((double)a, (double)a), q = __dmul_rn((double)b, (double)b);
    double hi = __dadd_rn(p, q);
    double r = __dsqrt_rn(hi);
    if (r == 0.0) return 0.f;
    long long low = __double_as_longlong(r) & ((1LL << 29) - 1);
    if (r >= 1.1754943508222875e-38 && r <= 3.4028234663852886e38 && llabs(low - (1LL << 28)) > 4)
        return __double2float_rn(r);
    double bb = __dsub_rn(hi, p);
    double lo = __dadd_rn(__dsub_rn(p, __dsub_rn(hi, bb)), __dsub_rn(q, bb));
    float c = __double2float_rn(r);
    if (isinf(c)) c = 3.40282347e38f;
    float up = c == 3.40282347e38f ? __int_as_float(0x7f800000) : nextafterf(c, __int_as_float(0x7f800000));
    double mu = isinf(up) ? __dadd_rn((double)c, 0x1p103) : __dmul_rn(__dadd_rn((double)c, (double)up), 0.5);
    int k = cs_cmp(hi, lo, __dmul_rn(mu, mu));
    if (k > 0 || (k == 0 && (isinf(up) || (__float_as_uint(up) & 1u) == 0u))) return up;
    if (c > 0.f) {
        float dn = nextafterf(c, 0.f);
        double md = __dmul_rn(__dadd_rn((double)c, (double)dn), 0.5);
        k = cs_cmp(hi, lo, __dmul_rn(md, md));
        if (k < 0 || (k == 0 && (__float_as_uint(dn) & 1u) == 0u)) return dn;
    }
    return c;
}

