// Pipe-Menon density compensation on the device: kernels/nufft/dcf.rs's fixed point over the
// grid, on the plan's cells and window weights, the complex tap phases recomputed from the
// trajectory in float64 as the CPU does. Grid scatter is atomic, so sums differ by ulps.
typedef unsigned int u32;
typedef unsigned long long u64;

#define MAX_J 16
#define BLOCK 256

__device__ void axis_taps(float k, u32 big_k, u32 j, u32 even, const float* w, float2* t) {
    double u = __ddiv_rn(__dmul_rn((double)k, (double)big_k), 6.283185307179586);
    double first = __dadd_rn(floor(__dsub_rn(u, (double)j / 2.0)), 1.0);
    double phi = even ? 3.141592653589793 / (double)big_k : 0.0;
    for (u32 q = 0; q < j; ++q) {
        double p = __dmul_rn(phi, __dsub_rn(__dsub_rn(u, first), (double)q));
        double sn, cs;
        sincos(p, &sn, &cs);
        t[q] = make_float2(w[q] * (float)cs, w[q] * (float)sn);
    }
}

__device__ float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void dcf_init(float* out, u32 m, u32 len) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < m) out[s] = s < len ? 1.0f : 0.0f;
}

// Per tap offset a: wc = w cos(phi a), ws = w sin(phi a); the tap's phase is exp(i phi a) up to
// a per-sample factor, which `dcf_pack` puts into y.
extern "C" __global__ void dcf_tap_weights(const float* w, u32 mj, u32 j, double phi, float* wc,
                                           float* ws) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mj) return;
    double sn, cs;
    sincos(phi * (double)(i % j), &sn, &cs);
    wc[i] = (float)((double)w[i] * cs);
    ws[i] = (float)((double)w[i] * sn);
}

// y_s = w_s exp(-i (phi0 (u0 - first0) + phi1 (u1 - first1))), the per-sample part of conj(T_s).
extern "C" __global__ void dcf_pack(const float* traj, u32 m, u32 k0, u32 k1, u32 j, double phi0,
                                    double phi1, const float* wt, float2* y) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    double u0 = __ddiv_rn(__dmul_rn((double)traj[s], (double)k0), 6.283185307179586);
    double u1 = __ddiv_rn(__dmul_rn((double)traj[m + s], (double)k1), 6.283185307179586);
    double f0 = __dsub_rn(u0, __dadd_rn(floor(__dsub_rn(u0, (double)j / 2.0)), 1.0));
    double f1 = __dsub_rn(u1, __dadd_rn(floor(__dsub_rn(u1, (double)j / 2.0)), 1.0));
    double sn, cs;
    sincos(-(phi0 * f0 + phi1 * f1), &sn, &cs);
    y[s] = make_float2(wt[s] * (float)cs, wt[s] * (float)sn);
}

// g0 = g0 - g1 + i (g2 + g3): the four real-weight scatters of exp(i phi0 a) exp(i phi1 b).
extern "C" __global__ void dcf_combine(float2* g0, const float2* g1, const float2* g2,
                                       const float2* g3, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 a = g0[i], b = g1[i], c = g2[i], d = g3[i];
    float re = a.x - b.x, im = a.y - b.y;
    float xr = c.x + d.x, xi = c.y + d.y;
    g0[i] = make_float2(re - xi, im + xr);
}

// w_s /= |sum_c T_s(c) grid[c]|.
extern "C" __global__ void dcf_update(const float* traj, u32 m, u32 len, u32 k0, u32 k1, u32 j,
                                      u32 even0, u32 even1, const u32* base, const float* w0,
                                      const float* w1, const float2* grid, float* wt) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= len) return;
    float2 ta[MAX_J], tb[MAX_J];
    axis_taps(traj[s], k0, j, even0, w0 + (u64)s * j, ta);
    axis_taps(traj[m + s], k1, j, even1, w1 + (u64)s * j, tb);
    u32 r0 = base[2 * s], c0 = base[2 * s + 1];
    float2 acc = make_float2(0.0f, 0.0f);
    for (u32 a = 0; a < j; ++a) {
        u32 row = ((r0 + a) % k0) * k1;
        float2 part = make_float2(0.0f, 0.0f);
        for (u32 b = 0; b < j; ++b) {
            float2 p = cmul(grid[row + (c0 + b) % k1], tb[b]);
            part.x += p.x;
            part.y += p.y;
        }
        float2 q = cmul(part, ta[a]);
        acc.x += q.x;
        acc.y += q.y;
    }
    wt[s] = wt[s] / hypot_cr(acc.x, acc.y);
}

// sums[0] = sum of the first `len` weights in float64: one block, fixed strides and tree.
extern "C" __global__ void dcf_sum(const float* wt, u32 len, double* sums) {
    __shared__ double sh[BLOCK];
    double v = 0.0;
    for (u32 s = threadIdx.x; s < len; s += BLOCK) v += (double)wt[s];
    sh[threadIdx.x] = v;
    __syncthreads();
    for (u32 off = BLOCK / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) sums[0] = sh[0];
}

extern "C" __global__ void dcf_scale(float* wt, u32 len, const double* sums) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= len) return;
    double mean = fmax(sums[0] / (double)len, 1e-12);
    wt[s] = (float)((double)wt[s] / mean);
}
