// IEEE constants as bit patterns: NVRTC has no math.h, so INFINITY and NAN are undefined there
// (source_gates.rs refuses them by name). RT_NAN_F/D is the host's Rust constant (f32::NAN /
// f64::NAN, positive quiet), the one NaN byte the plane writes.
#define RT_INF_F __int_as_float(0x7f800000)
#define RT_INF_D __longlong_as_double(0x7ff0000000000000ll)
#define RT_NAN_F __int_as_float(0x7fc00000)
#define RT_NAN_D __longlong_as_double(0x7ff8000000000000ll)
// The one NaN byte the plane writes (kernels/math/canon.rs): a kernel's store of a computed lane
// passes through rt_canon, so CUDA's 0x7fffffff never reaches an output. Moved lanes keep their bytes.
__device__ __forceinline__ float rt_canon(float x) { return x != x ? RT_NAN_F : x; }
__device__ __forceinline__ double rt_canon(double x) { return x != x ? RT_NAN_D : x; }
__device__ __forceinline__ float2 rt_canon(float2 z) { return make_float2(rt_canon(z.x), rt_canon(z.y)); }
__device__ __forceinline__ double2 rt_canon(double2 z) { return make_double2(rt_canon(z.x), rt_canon(z.y)); }
