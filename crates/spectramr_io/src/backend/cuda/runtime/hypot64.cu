// |z| of complex128 correctly rounded: kernels/math/exact.rs::hypot step for step (scaled
// double-double candidate, then the exact 256-bit midpoint comparison when unsure).
typedef unsigned __int128 h_u128;
struct HU256 { h_u128 hi, lo; };
__device__ __forceinline__ double h_pow2(int e) {
    return __longlong_as_double((long long)((unsigned long long)(e + 1023) << 52));
}
__device__ __forceinline__ double h_scale(double v, int e) {
    return __dmul_rn(__dmul_rn(v, h_pow2(e / 2)), h_pow2(e - e / 2));
}
__device__ __forceinline__ void h_parts(double v, unsigned long long* m, int* e) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    unsigned long long frac = b & ((1ull << 52) - 1);
    int exp = (int)(b >> 52);
    if (exp == 0) { *m = frac; *e = 1 - 1023 - 52; }
    else { *m = frac | (1ull << 52); *e = exp - 1023 - 52; }
}
__device__ HU256 h_sq(h_u128 a) {
    h_u128 a1 = a >> 64, a0 = a & (h_u128)0xffffffffffffffffull;
    h_u128 mid = a0 * a1, s = mid << 65, p = a0 * a0, lo = p + s;
    HU256 r = {a1 * a1 + (mid >> 63) + (h_u128)(lo < p), lo};
    return r;
}
__device__ HU256 h_add(HU256 a, HU256 b) {
    h_u128 lo = a.lo + b.lo;
    HU256 r = {a.hi + b.hi + (h_u128)(lo < a.lo), lo};
    return r;
}
__device__ int h_clz128(h_u128 v) {
    unsigned long long h = (unsigned long long)(v >> 64), l = (unsigned long long)v;
    return h ? __clzll(h) : 64 + (l ? __clzll(l) : 64);
}
__device__ int h_bits(HU256 v) { return v.hi ? 256 - h_clz128(v.hi) : 128 - h_clz128(v.lo); }
__device__ HU256 h_shl(HU256 v, unsigned s) {
    if (s == 0) return v;
    HU256 r;
    if (s < 128) { r.hi = v.hi << s | v.lo >> (128 - s); r.lo = v.lo << s; }
    else { r.hi = v.lo << (s - 128); r.lo = 0; }
    return r;
}
__device__ int h_cmp(HU256 a, HU256 b) {
    if (a.hi != b.hi) return a.hi > b.hi ? 1 : -1;
    return a.lo == b.lo ? 0 : (a.lo > b.lo ? 1 : -1);
}
// sqrt(n) 2^ey against the midpoint of (lm, le) and (hm, he).
__device__ int h_cmp_mid(HU256 n, int ey, unsigned long long lm, int le, unsigned long long hm,
                         int he) {
    int e = min(le, he);
    h_u128 m = ((h_u128)lm << (le - e)) + ((h_u128)hm << (he - e));
    HU256 r = h_sq(m);
    int d = 2 * ey - 2 * (e - 1), bl = h_bits(n) + d, br = h_bits(r);
    if (bl != br) return bl > br ? 1 : -1;
    return d >= 0 ? h_cmp(h_shl(n, (unsigned)d), r) : h_cmp(n, h_shl(r, (unsigned)-d));
}
__device__ double h_exact(double x, double y, double c) {
    if (x < y) { double t = x; x = y; y = t; }
    unsigned long long mx, my; int ex, ey;
    h_parts(x, &mx, &ex); h_parts(y, &my, &ey);
    if (my == 0) return x;
    if (ex - ey >= 28) return x;
    HU256 n = h_add(h_sq((h_u128)mx << (ex - ey)), h_sq((h_u128)my));
    const double INF = __longlong_as_double(0x7ff0000000000000ll), MAX = 1.7976931348623157e308;
    if (c == INF) c = MAX;
    for (int it = 0; it < 8; ++it) {
        unsigned long long cm, um; int ce, ue;
        h_parts(c, &cm, &ce);
        if (c == MAX) { um = 1; ue = 1024; } else h_parts(nextafter(c, INF), &um, &ue);
        int k = h_cmp_mid(n, ey, cm, ce, um, ue);
        if (k > 0) { c = c == MAX ? INF : nextafter(c, INF); if (c == INF) return c; continue; }
        if (k == 0) return (__double_as_longlong(c) & 1) ? (c == MAX ? INF : nextafter(c, INF)) : c;
        double lo = nextafter(c, -INF);
        unsigned long long lm; int le;
        h_parts(lo, &lm, &le);
        k = h_cmp_mid(n, ey, lm, le, cm, ce);
        if (k < 0) c = lo;
        else if (k == 0) return (__double_as_longlong(c) & 1) ? lo : c;
        else return c;
    }
    return c;  // unreachable: the candidate is within a few ulps
}
__device__ double hypot64_cr(double a, double b) {
    if (isinf(a) || isinf(b)) return __longlong_as_double(0x7ff0000000000000ll);
    if (isnan(a) || isnan(b)) return __longlong_as_double(0x7ff8000000000000ll);
    double x = fmax(fabs(a), fabs(b)), y = fmin(fabs(a), fabs(b));
    if (y == 0.0) return x;
    unsigned long long mx, my; int ex, ey;
    h_parts(x, &mx, &ex); h_parts(y, &my, &ey);
    if (ex - ey >= 28) return x;
    int k = ex + 52;
    double xs = h_scale(x, -k), ys = h_scale(y, -k);
    const double M = h_pow2(-95);
    double ph = __dmul_rn(xs, xs), pl = __fma_rn(xs, xs, -ph);
    double qh = __dmul_rn(ys, ys), ql = __fma_rn(ys, ys, -qh);
    double sh = __dadd_rn(ph, qh), z = __dsub_rn(sh, ph);
    double sl = __dadd_rn(__dadd_rn(__dsub_rn(ph, __dsub_rn(sh, z)), __dsub_rn(qh, z)), __dadd_rn(pl, ql));
    double r = __dsqrt_rn(sh), rh = __dmul_rn(r, r), rl = __fma_rn(r, r, -rh);
    double d = __ddiv_rn(__dadd_rn(__dsub_rn(__dsub_rn(sh, rh), rl), sl), __dmul_rn(2.0, r));
    double c = __dadd_rn(r, d), e = __dadd_rn(__dsub_rn(r, c), d);
    double hu = h_pow2(-53 + (c >= 2.0 ? 1 : 0)), hd = (c == 1.0 || c == 2.0) ? 0.5 * hu : hu;
    bool sure = __dsub_rn(hu, e) > M && __dadd_rn(hd, e) > M;
    if (sure && x >= 2.2250738585072014e-308 && k <= 1020) return h_scale(c, k);
    return h_exact(x, y, h_scale(c, k));
}
