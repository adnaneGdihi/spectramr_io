// Parity probes of the shared device helpers, each against its host twin (subject::probe).

// d2h_torch (runtime/half.cuh) of n float64: F16::from_f64.
extern "C" __global__ void hf_d2h(const double* x, unsigned short* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d2h_torch(x[i]);
}
// hypot_cr of n float32 pairs (a, b): exact::hypotf, NaN and infinity bytes included.
extern "C" __global__ void hy_f32(const float* x, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = hypot_cr(x[2 * i], x[2 * i + 1]);
}
// hypot64_cr of n float64 pairs: exact::hypot.
extern "C" __global__ void hy_f64(const double* x, double* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = hypot64_cr(x[2 * i], x[2 * i + 1]);
}
