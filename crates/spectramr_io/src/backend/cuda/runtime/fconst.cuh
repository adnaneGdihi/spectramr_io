// IEEE constants as bit patterns: NVRTC has no math.h, so INFINITY and NAN are undefined there
// (source_gates.rs refuses them by name). RT_NAN_F/D is the host's Rust constant (f32::NAN /
// f64::NAN, positive quiet), the one NaN byte the plane writes.
#define RT_INF_F __int_as_float(0x7f800000)
#define RT_INF_D __longlong_as_double(0x7ff0000000000000ll)
#define RT_NAN_F __int_as_float(0x7fc00000)
#define RT_NAN_D __longlong_as_double(0x7ff8000000000000ll)
// Pi, the one spelling: float32 pi is 0x40490fdb, and widening it is not RT_PI_D.
#define RT_PI_F 3.14159274101257324f
#define RT_PI_D 3.141592653589793
// The one NaN byte the plane writes (kernels/math/canon.rs): a kernel's store of a computed lane
// passes through rt_canon, so CUDA's 0x7fffffff never reaches an output. Moved lanes keep their bytes.
__device__ __forceinline__ float rt_canon(float x) { return x != x ? RT_NAN_F : x; }
__device__ __forceinline__ double rt_canon(double x) { return x != x ? RT_NAN_D : x; }
__device__ __forceinline__ float2 rt_canon(float2 z) { return make_float2(rt_canon(z.x), rt_canon(z.y)); }
__device__ __forceinline__ double2 rt_canon(double2 z) { return make_double2(rt_canon(z.x), rt_canon(z.y)); }
// The held halves travel as their bits (no cuda_fp16.h under NVRTC): f32::NAN as binary16 is
// 0x7e00 and as bfloat16 0x7fc0 (canon.rs F16_NAN / BF16_NAN).
__device__ __forceinline__ unsigned short rt_canon_f16(unsigned short h) {
    return ((h & 0x7c00u) == 0x7c00u && (h & 0x03ffu)) ? (unsigned short)0x7e00u : h;
}
__device__ __forceinline__ unsigned short rt_canon_bf16(unsigned short h) {
    return ((h & 0x7f80u) == 0x7f80u && (h & 0x007fu)) ? (unsigned short)0x7fc0u : h;
}
