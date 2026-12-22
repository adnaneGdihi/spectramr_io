// float16 bits as the host rounds them (core/half.rs).

// F16::from_f32: round to nearest even; a NaN keeps its top payload bits, quieted.
__device__ __forceinline__ unsigned short f2h(float x) {
    unsigned b = __float_as_uint(x), sign = (b >> 16) & 0x8000u, a = b & 0x7fffffffu;
    if (a > 0x7f800000u) return sign | 0x7e00u | ((a >> 13) & 0x01ffu);
    if (a >= 0x47800000u) return sign | 0x7c00u;
    if (a < 0x38800000u) return sign | (unsigned short)(__float_as_uint(__fadd_rn(__uint_as_float(a), 0.5f)) - 0x3f000000u);
    unsigned odd = (a >> 13) & 1u;
    return sign | (unsigned short)((a + 0xc8000000u + 0x0fffu + odd) >> 13);
}
// F16 to float32 from its bits: exact, and a NaN keeps its payload unquieted.
__device__ __forceinline__ float h2f(unsigned short h) {
    unsigned s = (unsigned)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    unsigned b;
    if (e == 0x1fu) {
        b = s | 0x7f800000u | (m << 13);
    } else if (e != 0) {
        b = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0) {
        b = s;
    } else {
        int k = 0;
        while (!(m & 0x400u)) { m <<= 1; ++k; }
        b = s | ((unsigned)(113 - k) << 23) | ((m & 0x3ffu) << 13);
    }
    return __uint_as_float(b);
}
// F16::from_f64, through float32 as torch casts (two roundings, deliberately): not numpy's
// single rounding (F16::from_f64_numpy), which no device op needs.
__device__ __forceinline__ unsigned short d2h_torch(double x) { return f2h(__double2float_rn(x)); }
