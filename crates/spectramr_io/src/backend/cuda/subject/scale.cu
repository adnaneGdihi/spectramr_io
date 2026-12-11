// FixedScale: uint8 -> x / d in float32 (code 0), float64 (1) or float32 rounded to float16 (2)
// by the host's F16::from_f32.
__device__ unsigned short fs_half(float x) {
    unsigned b = __float_as_uint(x), sign = (b >> 16) & 0x8000u, a = b & 0x7fffffffu;
    if (a > 0x7f800000u) return sign | 0x7e00u | ((a >> 13) & 0x01ffu);
    if (a >= 0x47800000u) return sign | 0x7c00u;
    if (a < 0x38800000u) return sign | (unsigned short)(__float_as_uint(__fadd_rn(__uint_as_float(a), 0.5f)) - 0x3f000000u);
    unsigned odd = (a >> 13) & 1u;
    return sign | (unsigned short)((a + 0xc8000000u + 0x0fffu + odd) >> 13);
}

extern "C" __global__ void fs_scale(const unsigned char* x, void* out, double d, unsigned code,
                                    unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (code == 1) {
        ((double*)out)[i] = __ddiv_rn((double)x[i], d);
        return;
    }
    float v = __fdiv_rn((float)x[i], (float)d);
    if (code == 2) ((unsigned short*)out)[i] = fs_half(v);
    else ((float*)out)[i] = v;
}
