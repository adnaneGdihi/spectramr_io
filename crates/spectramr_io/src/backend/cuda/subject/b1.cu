// DoubleAngleB1: acos(clamp(s1 / (2 s0 + eps), -1, 1)) / alpha per pixel, the host's operations
// in its order (NaN passes the clamp, as torch's), acos through runtime/acos.cu: bitwise the host
// in double, CUDA's acosf within a pinned ulp bound in single.

#define B1_BODY(T, ACOS)                                                                         \
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;            \
    if (i >= n) return;                                                                          \
    unsigned long long k = i / plane, p = i - k * plane;                                         \
    const T* item = x + k * chans * plane;                                                       \
    T a = item[p], b = item[(unsigned long long)stride[k] * plane + p];                          \
    T al = (T)alpha, e = (T)eps, one = (T)1;                                                     \
    T q = b / ((T)2 * a + e);                                                                    \
    q = q < -one ? -one : (q > one ? one : q);                                                   \
    out[i] = rt_canon(ACOS(q) / al);

extern "C" __global__ void b1_f4(const float* x, float* out, const unsigned* stride,
                                 unsigned long long chans, unsigned long long plane, double alpha,
                                 double eps, unsigned long long n) {
    B1_BODY(float, rt_acosf)
}

extern "C" __global__ void b1_f8(const double* x, double* out, const unsigned* stride,
                                 unsigned long long chans, unsigned long long plane, double alpha,
                                 double eps, unsigned long long n) {
    B1_BODY(double, rt_acos)
}
