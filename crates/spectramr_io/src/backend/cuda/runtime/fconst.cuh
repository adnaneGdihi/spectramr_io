// IEEE constants as bit patterns: NVRTC has no math.h, so INFINITY and NAN are undefined there
// (source_gates.rs refuses them by name). RT_NAN_F is the default quiet NaN, as f32::NAN.
#define RT_INF_F __int_as_float(0x7f800000)
#define RT_NAN_F __int_as_float(0x7fc00000)
