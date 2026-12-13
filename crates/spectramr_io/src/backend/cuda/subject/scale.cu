// FixedScale: uint8 -> x / d in float32 (code 0), float64 (1) or float32 rounded to float16 (2)
// by the host's F16::from_f32 (f2h, runtime/half.cuh).

extern "C" __global__ void fs_scale(const unsigned char* x, void* out, double d, unsigned code,
                                    unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (code == 1) {
        ((double*)out)[i] = __ddiv_rn((double)x[i], d);
        return;
    }
    float v = __fdiv_rn((float)x[i], (float)d);
    if (code == 2) ((unsigned short*)out)[i] = f2h(v);
    else ((float*)out)[i] = v;
}
