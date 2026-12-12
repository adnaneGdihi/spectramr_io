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
// F16::from_f64, through float32 as torch casts (two roundings, deliberately): not numpy's
// single rounding (F16::from_f64_numpy), which no device op needs.
__device__ __forceinline__ unsigned short d2h_torch(double x) { return f2h(__double2float_rn(x)); }
