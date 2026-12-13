// Reorient-to-RAS as a gather (core/reorient.rs `Gather`): out[b, i, j, k] =
// src[b * vol + base + i * t0 + j * t1 + k * t2], strides signed, one thread per output element
// (grid-stride). Pure data movement by element width, so the result is bitwise the host's. The
// 32-bit flavour is used when the volume batch has fewer than 2^31 elements (cheaper index math).

struct W16 { unsigned long long a, b; };  // two 8-byte moves: no 16-byte alignment is assumed

#define REORIENT(NAME, T, I, S)                                                                  \
extern "C" __global__ void NAME(const T* __restrict__ src, T* __restrict__ dst, I total, I n0,   \
                                I n1, I n2, S vol, S base, S t0, S t1, S t2) {                   \
    I step = (I)gridDim.x * blockDim.x;                                                          \
    for (I o = (I)blockIdx.x * blockDim.x + threadIdx.x; o < total; o += step) {                 \
        I q = o / n2, k = o - q * n2;                                                            \
        I p = q / n1, j = q - p * n1;                                                            \
        I b = p / n0, i = p - b * n0;                                                            \
        dst[o] = src[(S)b * vol + base + (S)i * t0 + (S)j * t1 + (S)k * t2];                     \
    }                                                                                            \
}

REORIENT(reorient_1_32, unsigned char, unsigned int, int)
REORIENT(reorient_2_32, unsigned short, unsigned int, int)
REORIENT(reorient_4_32, unsigned int, unsigned int, int)
REORIENT(reorient_8_32, unsigned long long, unsigned int, int)
REORIENT(reorient_16_32, W16, unsigned int, int)
REORIENT(reorient_1_64, unsigned char, unsigned long long, long long)
REORIENT(reorient_2_64, unsigned short, unsigned long long, long long)
REORIENT(reorient_4_64, unsigned int, unsigned long long, long long)
REORIENT(reorient_8_64, unsigned long long, unsigned long long, long long)
REORIENT(reorient_16_64, W16, unsigned long long, long long)
