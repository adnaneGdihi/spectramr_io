// BundleMultiEcho (transforms/device/echoes.rs): one thread per element of an echo's block
// (o0, o1, o2, o3) in C order; it reads the source element through the block's strides, casts it
// to T as the host's `as` cast does (round to nearest even), and writes it at `out + e`.
__device__ __forceinline__ float me_h2f(unsigned short h) {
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

template <typename T> __device__ __forceinline__ T me_cast(const unsigned char* p, unsigned code);
template <> __device__ __forceinline__ float me_cast<float>(const unsigned char* p, unsigned code) {
    switch (code) {
        case 0: return (float)*p;
        case 1: return (float)*(const signed char*)p;
        case 2: return (float)*(const short*)p;
        case 3: return (float)*(const unsigned short*)p;
        case 4: return __int2float_rn(*(const int*)p);
        case 5: return __uint2float_rn(*(const unsigned*)p);
        case 6: return __ll2float_rn(*(const long long*)p);
        case 7: return __ull2float_rn(*(const unsigned long long*)p);
        case 8: return me_h2f(*(const unsigned short*)p);
        case 9: return *(const float*)p;
        default: return __double2float_rn(*(const double*)p);
    }
}
template <> __device__ __forceinline__ double me_cast<double>(const unsigned char* p, unsigned code) {
    switch (code) {
        case 0: return (double)*p;
        case 1: return (double)*(const signed char*)p;
        case 2: return (double)*(const short*)p;
        case 3: return (double)*(const unsigned short*)p;
        case 4: return (double)*(const int*)p;
        case 5: return (double)*(const unsigned*)p;
        case 6: return __ll2double_rn(*(const long long*)p);
        case 7: return __ull2double_rn(*(const unsigned long long*)p);
        case 8: return (double)me_h2f(*(const unsigned short*)p);
        case 9: return (double)*(const float*)p;
        default: return *(const double*)p;
    }
}

template <typename T>
__device__ void me_echo(const unsigned char* src, T* out, unsigned code, unsigned size,
                        unsigned o1, unsigned o2, unsigned o3, unsigned long long s0,
                        unsigned long long s1, unsigned long long s2, unsigned long long s3,
                        unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long r = e;
    unsigned long long i3 = r % o3; r /= o3;
    unsigned long long i2 = r % o2; r /= o2;
    unsigned long long i1 = r % o1; r /= o1;
    unsigned long long at = r * s0 + i1 * s1 + i2 * s2 + i3 * s3;
    out[e] = me_cast<T>(src + at * size, code);
}

#define ME(TAG, T)                                                                              \
    extern "C" __global__ void me_echo_##TAG(const unsigned char* src, T* out, unsigned code,   \
                                             unsigned size, unsigned o1, unsigned o2, unsigned o3, \
                                             unsigned long long s0, unsigned long long s1,      \
                                             unsigned long long s2, unsigned long long s3,      \
                                             unsigned long long n) {                            \
        me_echo<T>(src, out, code, size, o1, o2, o3, s0, s1, s2, s3, n);                        \
    }
ME(f, float)
ME(d, double)
