// Additive noise on device batches (cuda/noise.rs): D1 `complex_gaussian` and the core library's
// `gaussian_noise` / `rician_noise`. Statistics are float64 partials in a fixed order (no
// atomics); the noise is the stream's normals at the host's counters, bitwise.

__device__ __forceinline__ float ns_val(const void* x, u32 cplx, u64 i) {
    if (cplx) { float2 z = ((const float2*)x)[i]; return hypot_cr(z.x, z.y); }
    return ((const float*)x)[i];
}

// Partials per group of `per` values of v (pass 0) or (v - mean[g])^2 (pass 1), v = |z| or x:
// grid (RBLK, groups), as st_sumsq.
extern "C" __global__ void ns_sum(const void* x, double* part, u64 per, u32 cplx, u32 pass,
                                  const double* mean) {
    __shared__ double acc[256];
    u32 blk = blockIdx.x, g = blockIdx.y;
    double m = pass ? mean[g] : 0.0, a = 0.0;
    for (u64 i = (u64)blk * blockDim.x + threadIdx.x; i < per; i += (u64)RBLK * blockDim.x) {
        double v = (double)ns_val(x, cplx, (u64)g * per + i);
        a += pass ? (v - m) * (v - m) : v;
    }
    acc[threadIdx.x] = a;
    __syncthreads();
    for (u32 k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) acc[threadIdx.x] += acc[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[(u64)g * RBLK + blk] = acc[0];
}

__device__ __forceinline__ double ns_total(const double* part, u32 g) {
    double t = 0.0;
    for (u32 k = 0; k < RBLK; ++k) t += part[(u64)g * RBLK + k];
    return t;
}

extern "C" __global__ void ns_mean(const double* part, double* mean, u32 groups, double per) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < groups) mean[g] = ns_total(part, g) / per;
}

// `_noise_sigma`: max(0.3 θ sd, 0.05 θ) with Python's max (a NaN sd stays NaN), sd the float32
// unbiased std (NaN for one value).
extern "C" __global__ void ns_core_sigma(const double* part, float* sigma, u32 groups, double dof,
                                         double theta) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    double sd = dof <= 0.0 ? RT_NAN_D : (double)(float)sqrt(ns_total(part, g) / dof);
    double a = 0.3 * theta * sd, b = 0.05 * theta;
    sigma[g] = (float)(b > a ? b : a);
}

// D1's sigma: f32(sqrt(sum / per)) floored at 1e-8 (NaN kept), / den / root2.
extern "C" __global__ void ns_cg_sigma(const double* part, float* sigma, u32 nb, double per,
                                       float den, float root2) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nb) return;
    float rms = (float)sqrt(ns_total(part, s) / per);
    if (rms < 1e-8f) rms = 1e-8f;
    sigma[s] = __fdiv_rn(__fdiv_rn(rms, den), root2);
}

// out = x + noise, sample s = i / n, group sigma[s / spg]. mode 0 complex `add_scaled`, 1 complex
// rician (each part scaled, then added), 2 real `x + s a`, 3 real `sign(x) rician(|x|, a, b, s)`.
extern "C" __global__ void ns_add(const void* x, void* out, const float* sigma, u64 total, u64 n,
                                  u32 spg, u32 mode, u64 seed, u64 stride, u64 off_re,
                                  u64 off_im) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 smp = i / n, j = i % n;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    float g = sigma[smp / spg];
    float a = normal_f32(k0, k1, smp * stride + off_re + j);
    if (mode == 2) {
        float v = ((const float*)x)[i];
        ((float*)out)[i] = rt_canon(__fadd_rn(v, __fmul_rn(g, a)));
        return;
    }
    float b = normal_f32(k0, k1, smp * stride + off_im + j);
    if (mode == 3) {
        float v = ((const float*)x)[i];
        float u = __fadd_rn(fabsf(v), __fmul_rn(a, g)), w = __fmul_rn(b, g);
        float r = __fsqrt_rn(__fadd_rn(__fmul_rn(u, u), __fmul_rn(w, w)));
        float sg = (float)(0.0f < v) - (float)(v < 0.0f);
        ((float*)out)[i] = rt_canon(__fmul_rn(sg, r));
        return;
    }
    float2 z = ((const float2*)x)[i];
    float2 d = mode == 0 ? mul_real(make_float2(a, b), g)
                         : make_float2(__fmul_rn(a, g), __fmul_rn(b, g));
    ((float2*)out)[i] = rt_canon(add_alpha(z, d));
}
