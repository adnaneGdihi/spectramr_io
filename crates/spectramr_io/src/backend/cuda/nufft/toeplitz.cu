// Toeplitz normal operator kernels; conventions are kernels/nufft/toeplitz.rs's.

// `n` unit samples, the adjoint's input when the kernel is built.
extern "C" __global__ void toep_ones(float2* y, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i < n) y[i] = make_float2(1.0f, 0.0f);
}

// The circulant layout on the `(2 N0, 2 N1)` grid: cell `m` takes image index `(m + N) mod 2N`,
// and the lag -N cells (`m0 == N0` or `m1 == N1`) are zero, as the host's.
extern "C" __global__ void toep_roll(const float2* t, float2* g, unsigned n0, unsigned n1,
                                     unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned b0 = 2 * n0, b1 = 2 * n1;
    unsigned m1 = i % b1, m0 = i / b1;
    g[i] = (m0 == n0 || m1 == n1)
               ? make_float2(0.0f, 0.0f)
               : t[(unsigned long long)((m0 + n0) % b0) * b1 + (m1 + n1) % b1];
}

// `y = g * s` per component, the host's `*v *= scale`.
extern "C" __global__ void toep_scale(const float2* g, float2* y, float s, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 v = g[i];
    y[i] = make_float2(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
}

// Images `(items, H, W)` placed top-left on zero grids `(items, 2H, 2W)`.
extern "C" __global__ void toep_pad(const float2* z, float2* g, unsigned h, unsigned w,
                                    unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned q = i % (2 * w), p = (i / (2 * w)) % (2 * h);
    unsigned long long it = i / (4ull * h * w);
    g[i] = (p < h && q < w) ? z[(it * h + p) * w + q] : make_float2(0.0f, 0.0f);
}

// `g *= khat` per grid, in the host's complex product order.
extern "C" __global__ void toep_mul(float2* g, const float2* kh, unsigned long long cells,
                                    unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 a = g[i], b = kh[i % cells];
    g[i] = make_float2(__fsub_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)),
                       __fadd_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x)));
}

// The top-left `(H, W)` of each grid `(items, 2H, 2W)` into images `(items, H, W)`.
extern "C" __global__ void toep_crop(const float2* g, float2* y, unsigned h, unsigned w,
                                     unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long it = i / ((unsigned long long)h * w), r = i % ((unsigned long long)h * w);
    y[i] = rt_canon(g[(it * 2 * h + r / w) * 2 * w + r % w]);
}
