// Stage-transform kernels on (B, C, X, Y, Z) float32 batches, one item per subject image;
// compiled by NVRTC after kernels/cuda/rng.cu. Every float operation the host rounds is written
// with an explicit-rounding intrinsic so nothing contracts to a fused multiply-add.

#define RBLK 256

// RandomRicianNoise (transforms/project/intensity_aug.rs): sqrt((x + a s)^2 + (b s)^2) with
// (a, b) draws [0, n) and [n, 2n) of the item's float64 normal stream, rounded to float32.
__device__ __forceinline__ float rician(float x, double a, double b, float s) {
    float u = __fadd_rn(x, __fmul_rn((float)a, s)), v = __fmul_rn((float)b, s);
    return __fsqrt_rn(__fadd_rn(__fmul_rn(u, u), __fmul_rn(v, v)));
}

// One thread per voxel pair (2t, 2t + 1) of an item of n voxels: the real parts share block t.
// sig: each item's float32 noise level; zero leaves the item untouched, as the host returns.
extern "C" __global__ void tf_rician(const float* x, float* out, const u64* seeds,
                                     const float* sig, u64 n, u32 nb) {
    u64 pairs = (n + 1) / 2;
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (u64)nb * pairs) return;
    u64 item = g / pairs, t = g % pairs, i = 2 * t;
    const float* xi = x + item * n;
    float* oi = out + item * n;
    float s = sig[item];
    if (s == 0.0f) {
        oi[i] = xi[i];
        if (i + 1 < n) oi[i + 1] = xi[i + 1];
        return;
    }
    u64 seed = seeds[item];
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    double a0, a1, b0, b1;
    normal_f64_pair(k0, k1, t, &a0, &a1);
    if (!(n & 1)) {
        normal_f64_pair(k0, k1, n / 2 + t, &b0, &b1);
    } else {
        b0 = normal_f64(k0, k1, n + i);
        b1 = i + 1 < n ? normal_f64(k0, k1, n + i + 1) : 0.0;
    }
    oi[i] = rician(xi[i], a0, b0, s);
    if (i + 1 < n) oi[i + 1] = rician(xi[i + 1], a1, b1, s);
}

// BiasField (transforms/intensity.rs bias_field, multiply_field): the field summed term by term
// in float64 from the host's axis factors, exp, float32 (1 / e inverted), times every channel.
// tab: per item, per term, X then Y then Z factors.
extern "C" __global__ void tf_bias(const float* x, float* out, const double* tab, u32 nb, u32 c,
                                   u32 nx, u32 ny, u32 nz, u32 terms, u32 invert) {
    u64 vox = (u64)nx * ny * nz;
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (u64)nb * vox) return;
    u64 item = g / vox, v = g % vox;
    u32 a = (u32)(v / ((u64)ny * nz)), b = (u32)((v / nz) % ny), z = (u32)(v % nz);
    u64 per = (u64)nx + ny + nz;
    const double* t = tab + item * terms * per;
    double f = 0.0;
    for (u32 k = 0; k < terms; ++k, t += per)
        f = __dadd_rn(f, __dmul_rn(__dmul_rn(t[a], t[nx + b]), t[nx + ny + z]));
    float e = (float)exp(f);
    if (invert) e = __fdiv_rn(1.0f, e);
    for (u32 ch = 0; ch < c; ++ch) {
        u64 at = (item * c + ch) * vox + v;
        out[at] = __fmul_rn(x[at], e);
    }
}

// (v, 0) of the float32 x.
extern "C" __global__ void tf_lift(const float* x, float2* z, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) z[i] = make_float2(x[i], 0.0f);
}

// Ghosting (transforms/kspace.rs) on the unnormalised FFT y in place: the centred plane j of
// uncentred plane k along the item's axis is (k + n/2) mod n; planes with j % ng == 0 outside
// the restored [lo, hi) are scaled by w. tab per item: axis, ng, lo, hi, w, skip.
extern "C" __global__ void tf_ghost(float2* y, const float* tab, u32 c, u32 nx, u32 ny, u32 nz,
                                    u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 vox = (u64)nx * ny * nz, item = i / vox / c, v = i % vox;
    const float* p = tab + 6 * item;
    if (p[5] != 0.0f) return;
    u32 axis = (u32)p[0], ng = (u32)p[1], lo = (u32)p[2], hi = (u32)p[3];
    u32 n = axis == 0 ? nx : axis == 1 ? ny : nz;
    u64 inner = axis == 0 ? (u64)ny * nz : axis == 1 ? nz : 1;
    u32 k = (u32)((v / inner) % n), j = (k + n / 2) % n;
    if (j % ng == 0 && !(j >= lo && j < hi)) {
        float w = p[4];
        y[i] = make_float2(__fmul_rn(y[i].x, w), __fmul_rn(y[i].y, w));
    }
}

// out = Re(z) s, or x itself for an item the host leaves untouched (skip flag at tab[stride k + at]).
extern "C" __global__ void tf_real(const float2* z, const float* x, float* out, const float* tab,
                                   u32 stride, u32 at, u64 per, u64 total, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = tab[stride * (i / per) + at] != 0.0f ? x[i] : __fmul_rn(z[i].x, s);
}

// max |y| per channel (hypotf; NaN wins, as the host's fold): partials over grid (RBLK, B C).
extern "C" __global__ void tf_peak(const float2* y, float* part, u64 per) {
    __shared__ float acc[256];
    const float2* p = y + (u64)blockIdx.y * per;
    float m = -3.402823466e+38f;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < per; i += (u64)RBLK * blockDim.x) {
        float v = hypotf(p[i].x, p[i].y);
        if (v > m || isnan(v)) m = v;
    }
    acc[threadIdx.x] = m;
    __syncthreads();
    for (u32 k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) {
            float v = acc[threadIdx.x + k];
            if (v > acc[threadIdx.x] || isnan(v)) acc[threadIdx.x] = v;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) part[(u64)blockIdx.y * RBLK + blockIdx.x] = acc[0];
}

// Spike `step` of every channel: y[idx] += (peak f r) times the conjugate shift phase. tab per
// (item, slot): valid, f, ramp re, ramp im, phase re, phase im; idx: the uncentred voxel.
extern "C" __global__ void tf_spike(float2* y, const float* part, const float* tab, const u32* idx,
                                    u32 nch, u32 c, u32 slots, u32 step, u64 per, u32 invert) {
    u32 ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= nch) return;
    u64 slot = (u64)(ch / c) * slots + step;
    const float* p = tab + 6 * slot;
    if (p[0] == 0.0f) return;
    float peak = -3.402823466e+38f;
    for (u32 k = 0; k < RBLK; ++k) {
        float v = part[(u64)ch * RBLK + k];
        if (v > peak || isnan(v)) peak = v;
    }
    float a = __fmul_rn(peak, p[1]);
    float dr = __fmul_rn(a, p[2]), di = __fmul_rn(a, p[3]);
    float er = __fsub_rn(__fmul_rn(dr, p[4]), __fmul_rn(di, p[5]));
    float ei = __fadd_rn(__fmul_rn(dr, p[5]), __fmul_rn(di, p[4]));
    float2* v = y + (u64)ch * per + idx[slot];
    *v = invert ? make_float2(__fsub_rn(v->x, er), __fsub_rn(v->y, ei))
                : make_float2(__fadd_rn(v->x, er), __fadd_rn(v->y, ei));
}

// Draws [start, start + n) of the stream's float64 normal, for a test against Stream.
extern "C" __global__ void tf_normal64(double* out, u64 n, u64 seed, u64 start) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = normal_f64((u32)seed, (u32)(seed >> 32), start + i);
}

// RandomMotionBlur (transforms/project/motion_blur.rs over kernels/conv/dense.rs correlate3):
// each output sums w[i, j, l] x[a + i - r, b + j - r, c + l - r] in float64 over (i, j, l) in
// order, out-of-volume taps skipped, rounded once: the host's order, so the result is bitwise.
// A thread owns ZR consecutive outputs along the last axis; grid row y is the item. w: per item
// k^3 float64 weights; skip[item] != 0 copies the item.
#define ZR 8
extern "C" __global__ void tf_blur(const float* x, float* out, const double* w, const float* skip,
                                   u32 c, u32 nx, u32 ny, u32 nz, u32 k) {
    u64 item = blockIdx.y;
    u64 zt = (nz + ZR - 1) / ZR;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)c * nx * ny * zt) return;
    u32 z0 = (u32)(t % zt) * ZR;
    u64 row = t / zt;
    u32 b = (u32)(row % ny), a = (u32)((row / ny) % nx), ch = (u32)(row / ny / nx);
    u64 vol = (u64)nx * ny * nz;
    const float* src = x + (item * c + ch) * vol;
    float* dst = out + (item * c + ch) * vol + ((u64)a * ny + b) * nz + z0;
    u32 nr = nz - z0 < ZR ? nz - z0 : ZR;
    if (skip[item] != 0.0f) {
        const float* s = src + ((u64)a * ny + b) * nz + z0;
        for (u32 r = 0; r < nr; ++r) dst[r] = s[r];
        return;
    }
    const double* wk = w + item * k * k * k;
    int rk = (int)k / 2;
    double acc[ZR];
    for (u32 r = 0; r < ZR; ++r) acc[r] = 0.0;
    for (u32 i = 0; i < k; ++i) {
        int sa = (int)a + (int)i - rk;
        if (sa < 0 || sa >= (int)nx) continue;
        for (u32 j = 0; j < k; ++j) {
            int sb = (int)b + (int)j - rk;
            if (sb < 0 || sb >= (int)ny) continue;
            const float* line = src + ((u64)sa * ny + sb) * nz;
            const double* wl = wk + (i * k + j) * k;
            for (u32 l = 0; l < k; ++l) {
                double wt = __ldg(wl + l);
#pragma unroll
                for (u32 r = 0; r < ZR; ++r) {
                    int sz = (int)(z0 + r + l) - rk;
                    if (r < nr && sz >= 0 && sz < (int)nz)
                        acc[r] = __dadd_rn(acc[r], __dmul_rn(wt, (double)__ldg(line + sz)));
                }
            }
        }
    }
    for (u32 r = 0; r < nr; ++r) dst[r] = (float)acc[r];
}
