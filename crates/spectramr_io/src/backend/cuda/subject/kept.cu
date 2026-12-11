// KeptMeasurementCheck: one block per item counts the nonzero mask entries of the centred
// acs x acs window (all channels, all depth) and, when any is missing, writes status 1 and the
// aux slots (acs, percent), the percent the float32 share rounded half-even as `.0%` prints it.
__device__ __forceinline__ bool km_nz(float v) { return v != 0.0f; }
__device__ __forceinline__ bool km_nz(double v) { return v != 0.0; }
__device__ __forceinline__ bool km_nz(float2 v) { return v.x != 0.0f || v.y != 0.0f; }
__device__ __forceinline__ bool km_nz(double2 v) { return v.x != 0.0 || v.y != 0.0; }
template <typename T> __device__ __forceinline__ bool km_nz(T v) { return v != 0; }
template <typename T>
__device__ void km_window(const T* mask, unsigned c, unsigned h, unsigned w, unsigned d,
                          const long long* acs, int* status, double* aux) {
    __shared__ unsigned long long part[256];
    unsigned item = blockIdx.x;
    long long a = acs[item];
    unsigned long long ar = a < (long long)h ? (unsigned long long)a : h;
    unsigned long long ac = a < (long long)w ? (unsigned long long)a : w;
    unsigned long long r0 = h / 2 - ar / 2, c0 = w / 2 - ac / 2;
    unsigned long long total = (unsigned long long)c * ar * ac * d, seen = 0;
    const T* m = mask + (unsigned long long)item * c * h * w * d;
    for (unsigned long long i = threadIdx.x; i < total; i += blockDim.x) {
        unsigned long long z = i % d, q = i / d, j = q % ac, r = (q / ac) % ar, ch = q / ac / ar;
        seen += km_nz(m[((ch * h + r0 + r) * w + c0 + j) * d + z]);
    }
    part[threadIdx.x] = seen;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) part[threadIdx.x] += part[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x) return;
    if (a <= 0 || part[0] >= total) { status[item] = 0; return; }
    double share = (double)((float)part[0] / (float)total);
    aux[2 * item] = (double)a;
    aux[2 * item + 1] = rint(share * 100.0);
    status[item] = 1;
}
#define KM(TAG, T)                                                                               \
    extern "C" __global__ void km_window_##TAG(const T* mask, unsigned c, unsigned h, unsigned w, \
                                               unsigned d, const long long* acs, int* status,    \
                                               double* aux) {                                    \
        km_window<T>(mask, c, h, w, d, acs, status, aux);                                        \
    }
KM(f4, float)
KM(f8, double)
KM(u1, unsigned char)
KM(i2, short)
KM(u2, unsigned short)
KM(i4, int)
KM(i8, long long)
KM(c8, float2)
KM(c16, double2)
extern "C" __global__ void km_pass(int* status, unsigned b) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b) status[i] = 0;
}
