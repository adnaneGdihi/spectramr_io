// IEEE constants as bit patterns: NVRTC has no math.h, so INFINITY and NAN are undefined there
// (source_gates.rs refuses them by name). The two NaNs differ on purpose: RT_NAN_F/D is the
// host's Rust constant (f32::NAN / f64::NAN, positive quiet) that a host function returns by
// name (exact::hypotf); RT_X86_INVALID_NAN_F/D is the negative default NaN x86 arithmetic writes
// for an invalid operation (inf - inf, 0 * inf, sqrt(-1)), which runtime/x86nan.cu copies.
#define RT_INF_F __int_as_float(0x7f800000)
#define RT_INF_D __longlong_as_double(0x7ff0000000000000ll)
#define RT_NAN_F __int_as_float(0x7fc00000)
#define RT_NAN_D __longlong_as_double(0x7ff8000000000000ll)
#define RT_X86_INVALID_NAN_F __int_as_float((int)0xffc00000u)
#define RT_X86_INVALID_NAN_D __longlong_as_double((long long)0xfff8000000000000ull)
