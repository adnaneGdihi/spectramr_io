// kernels/math/powpos.rs on the device: pow_pos (the definition) operation for operation, every
// operation an explicit-rounding intrinsic, so its float32 result is the CPU's bit for bit whatever
// the module's --fmad setting. No CUDA libm call. Domain: positive finite m, |g ln m| < 700.
// pow_fast below need not share the host's operation order: both fast paths accept a lane only
// where their error bound proves the float32 rounding of pow_pos, so each returns that rounding,
// and tests/test_powpos_cuda.py checks it on every positive float32.

__device__ __forceinline__ double pp_c(unsigned long long b) { return __longlong_as_double((long long)b); }

// 1 / (2 n + 1), n = 0..9.
__device__ __forceinline__ double pp_inv_odd(int n) {
    const unsigned long long t[10] = {
        0x3ff0000000000000ULL, 0x3fd5555555555555ULL, 0x3fc999999999999aULL,
        0x3fc2492492492492ULL, 0x3fbc71c71c71c71cULL, 0x3fb745d1745d1746ULL,
        0x3fb3b13b13b13b14ULL, 0x3fb1111111111111ULL, 0x3fae1e1e1e1e1e1eULL,
        0x3faaf286bca1af28ULL};
    return pp_c(t[n]);
}

// 1 / n!, n = 0..13.
__device__ __forceinline__ double pp_inv_fact(int n) {
    const unsigned long long t[14] = {
        0x3ff0000000000000ULL, 0x3ff0000000000000ULL, 0x3fe0000000000000ULL,
        0x3fc5555555555555ULL, 0x3fa5555555555555ULL, 0x3f81111111111111ULL,
        0x3f56c16c16c16c17ULL, 0x3f2a01a01a01a01aULL, 0x3efa01a01a01a01aULL,
        0x3ec71de3a556c734ULL, 0x3e927e4fb7789f5cULL, 0x3e5ae64567f544e4ULL,
        0x3e21eed8eff8d898ULL, 0x3de6124613a86d09ULL};
    return pp_c(t[n]);
}

#define PP_LN2_HI 0x3fe62e42fee00000ULL
#define PP_LN2_LO 0x3dea39ef35793c76ULL

// `ln_f32`: ln m in float64 for a positive normal or subnormal float32 m.
__device__ __forceinline__ double pp_ln_f32(float m) {
    double x = (double)m;
    unsigned long long bits = (unsigned long long)__double_as_longlong(x);
    long long e = (long long)((bits >> 52) & 0x7ff) - 1023;
    double f = pp_c((bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);
    bool big = f >= pp_c(0x3ff6a09e667f3bcdULL);
    f = big ? __dmul_rn(f, 0.5) : f;
    double ed = (double)(e + (big ? 1 : 0));
    double s = __ddiv_rn(__dsub_rn(f, 1.0), __dadd_rn(f, 1.0));
    double z = __dmul_rn(s, s);
    double p = pp_inv_odd(9);
    for (int n = 8; n >= 1; --n) p = __dadd_rn(__dmul_rn(p, z), pp_inv_odd(n));
    double s2 = __dmul_rn(2.0, s);
    double lnf = __dadd_rn(s2, __dmul_rn(__dmul_rn(s2, z), p));
    return __dadd_rn(__dmul_rn(ed, pp_c(PP_LN2_HI)), __dadd_rn(lnf, __dmul_rn(ed, pp_c(PP_LN2_LO))));
}

// `exp_f64`: exp y in float64 for |y| < 700 (Rust's round: half away from zero, as round()).
__device__ __forceinline__ double pp_exp_f64(double y) {
    double k = round(__dmul_rn(y, pp_c(0x3ff71547652b82feULL)));
    double r = __dsub_rn(__dsub_rn(y, __dmul_rn(k, pp_c(PP_LN2_HI))), __dmul_rn(k, pp_c(PP_LN2_LO)));
    double p = pp_inv_fact(13);
    for (int n = 12; n >= 0; --n) p = __dadd_rn(__dmul_rn(p, r), pp_inv_fact(n));
    return __dmul_rn(p, pp_c((unsigned long long)((long long)k + 1023) << 52));
}

// `pow_pos`: m^g rounded to float32.
__device__ __forceinline__ float pow_pos(float m, double g) {
    return __double2float_rn(pp_exp_f64(__dmul_rn(g, pp_ln_f32(m))));
}

// e^y rounded to float32 from pp_exp_f64 (a few float64 ulp), so the correctly rounded value but
// within ~1e-15 of a float32 midpoint: glibc's expf (< 0.502 ulp) agrees with it there too in
// practice. Outside [-110, 89] the float32 result is 0 or +Inf whatever the method; NaN passes.
__device__ __forceinline__ float exp_f32(float y) {
    if (isnan(y)) return y;
    if (y < -110.0f) return 0.0f;
    if (y > 89.0f) return RT_INF_F;
    return __double2float_rn(pp_exp_f64((double)y));
}

// The device's fast path for pow_pos: powpos.rs::pow_fast's tables and polynomials, evaluated with
// fused multiply-adds, a shifter for round(y 64/ln2) and the exponent added to the high word. It
// is not powpos.rs's operation order, and need not be: a lane is accepted only where its 29
// dropped bits sit farther than PF_ZIV_UNIT (1 + |g| + 2|y|) + 1 from a float32 midpoint, a
// bound every step here meets with less error than the host's, so an accepted lane rounds as
// pow_pos does (tests/test_powpos_cuda.py holds it to the host on every float32). Subnormal m and
// |y| >= 87 (results near the float32 normal range's ends) set *ok false; the caller takes
// pow_pos there.
#define PF_ZIV_UNIT 128.0
// The tables in shared memory, (1/c, -ln c) paired for one 16-byte load: a warp's 32 lanes index
// them at random, which the read-only cache serves one sector at a time.
struct PfTab {
    double2 il[128];
    double ex2[64];
};
// Every thread of the block calls it before any returns.
__device__ __forceinline__ void pf_load(PfTab* t) {
    for (int k = threadIdx.x; k < 128; k += blockDim.x)
        t->il[k] = make_double2(pp_c(PF_INV[k]), pp_c(PF_LNC[k]));
    for (int k = threadIdx.x; k < 64; k += blockDim.x) t->ex2[k] = pp_c(PF_EXP2[k]);
    __syncthreads();
}
__device__ __forceinline__ float pow_fast(float m, double g, const PfTab* tab, bool* ok) {
    unsigned int b = __float_as_uint(m);
    int i = (int)(b >> 16) & 127;
    double e = (double)((int)(b >> 23) - 127);
    double f = (double)__uint_as_float((b & 0x7fffffu) | 0x3f800000u);
    // f has 24 bits and PF_INV[i] 28, so the product is exact and the fma is powpos.rs's r.
    double2 il = tab->il[i];
    double r = __fma_rn(f, il.x, -1.0);
    double p = __fma_rn(r, -1.0 / 6.0, 0.2);
    p = __fma_rn(r, p, -0.25);
    p = __fma_rn(r, p, 1.0 / 3.0);
    p = __fma_rn(r, p, -0.5);
    p = __fma_rn(r, p, 1.0);
    p = __dmul_rn(r, p);
    double ln = __fma_rn(e, pp_c(PP_LN2_HI),
                         __dadd_rn(il.y, __fma_rn(e, pp_c(PP_LN2_LO), p)));
    double y = __dmul_rn(g, ln);
    *ok = b >= 0x00800000u && fabs(y) < 87.0;
    if (!*ok) return 0.0f;
    const double shifter = 6755399441055744.0;  // 1.5 2^52: the sum's low word is round(y 64/ln2)
    double kd = __fma_rn(y, pp_c(0x40571547652b82feULL), shifter);
    int ki = __double2loint(kd);
    kd = __dsub_rn(kd, shifter);
    double rr = __fma_rn(-kd, pp_c(0x3f862e42fee00000ULL), y);
    rr = __fma_rn(-kd, pp_c(0x3d8a39ef35793c76ULL), rr);
    double q = __fma_rn(rr, 1.0 / 120.0, 1.0 / 24.0);
    q = __fma_rn(rr, q, 1.0 / 6.0);
    q = __fma_rn(rr, q, 0.5);
    q = __fma_rn(rr, q, 1.0);
    q = __dmul_rn(rr, q);
    double t = tab->ex2[ki & 63];
    double a = __fma_rn(t, q, t);
    // |y| < 87 bounds |ki| by 8032: kd is exact, kd times the high ln2/64 part (32 bits) is exact,
    // |rr| <= ln2/128 as with round(), and ki >> 6 in [-126, 125] keeps the high-word add and a a
    // normal float32 value.
    a = __hiloint2double(__double2hiint(a) + ((ki >> 6) << 20), __double2loint(a));
    double low = (double)(__double2loint(a) & 0x1fffffff);
    double margin = __fma_rn(PF_ZIV_UNIT, __fma_rn(2.0, fabs(y), __dadd_rn(1.0, fabs(g))), 1.0);
    *ok = fabs(__dsub_rn(low, 268435456.0)) > margin;
    return __double2float_rn(a);
}
