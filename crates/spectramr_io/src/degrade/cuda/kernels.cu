// Degrade-stage kernels, compiled by NVRTC at run time; conventions are degrade/'s.
// Every float operation the host rounds is written with an explicit-rounding intrinsic, so no
// contraction moves a value off the host's: the draws and the bilinear taps are bitwise.
typedef unsigned int u32;
typedef unsigned long long u64;

#define RBLK 256

// The centred FFT's shifts folded into indexing: fft2c(x) at k is fft(z) at sh(k), z[sh(j)] = x[j].
__device__ __forceinline__ u32 sh(u32 j, u32 n) { u32 v = j + (n + 1) / 2; return v >= n ? v - n : v; }
__device__ __forceinline__ u32 ush(u32 i, u32 n) { u32 v = i + n / 2; return v >= n ? v - n : v; }

// torch's complex multiply by the real (m, 0): signed zeros and 0 * inf kept (`mul_real`).
__device__ __forceinline__ float2 mul_real(float2 z, float m) {
    return make_float2(__fsub_rn(__fmul_rn(z.x, m), __fmul_rn(z.y, 0.0f)),
                       __fadd_rn(__fmul_rn(z.x, 0.0f), __fmul_rn(z.y, m)));
}
// `a + b` as torch adds complex tensors (`add_alpha`).
__device__ __forceinline__ float2 add_alpha(float2 a, float2 b) {
    return make_float2(__fadd_rn(a.x, __fsub_rn(b.x, __fmul_rn(b.y, 0.0f))),
                       __fadd_rn(a.y, __fadd_rn(__fmul_rn(b.x, 0.0f), b.y)));
}
// num_complex's `a * b`.
__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(__fsub_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)),
                       __fadd_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x)));
}
__device__ __forceinline__ float2 scale2(float2 z, float s) {
    return make_float2(__fmul_rn(z.x, s), __fmul_rn(z.y, s));
}

// (v, 0) of the float32 x: a real call's complex input.
extern "C" __global__ void st_lift(const float* x, float2* z, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) z[i] = make_float2(x[i], 0.0f);
}

// |z|, torch's complex64 abs (hypotf).
extern "C" __global__ void st_abs(const float2* src, float* dst, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = hypotf(src[i].x, src[i].y);
}

// A k-space window on the unnormalised FFT `y` in place: y[i] = mul_real(y[i] s, m[k]), k =
// ush(i); `per` 0 line, 1 point, 2 column; `ps` one table per sample of `c` coils.
extern "C" __global__ void st_window(float2* y, const float* m, u32 h, u32 w, u64 total,
                                     u32 per, u32 ps, u32 c, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, p = i / hw;
    u32 r = (u32)(i % hw), ky = ush(r / w, h), kx = ush(r % w, w);
    u64 n = per == 0 ? h : per == 1 ? hw : w;
    u64 at = per == 0 ? ky : per == 1 ? (u64)ky * w + kx : kx;
    if (ps) at += (p / c) * n;
    y[i] = mul_real(scale2(y[i], s), m[at]);
}

// torch's 2-D bilinear grid_sample, zeros padding, align_corners false, of the rotation grid
// (grid_sample_rows.rs `Taps2`): sample s rendered in pose `pose` into FFT order.
// tab: bx[w], by[h], kx[w], ky[h], cs[B * np * 2], d[B * per].
extern "C" __global__ void st_rigid_render(const float2* x, float2* z, const float* tab,
                                           u32 nb, u32 c, u32 h, u32 w, u32 np, u32 pose) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= (u64)nb * hw) return;
    u32 s = (u32)(i / hw), r = (u32)(i % hw), iy = r / w, ix = r % w;
    u32 y = ush(iy, h), xo = ush(ix, w);
    const float* bx = tab;
    const float* by = tab + w;
    const float* cs = tab + 2 * (w + h) + 2 * ((u64)s * np + pose);
    float co = cs[0], si = cs[1];
    float gx = __fadd_rn(__fmul_rn(bx[xo], co), __fmul_rn(by[y], -si));
    float gy = __fadd_rn(__fmul_rn(bx[xo], si), __fmul_rn(by[y], co));
    float fx = __fmaf_rn(__fadd_rn(gx, 1.0f), (float)w / 2.0f, -0.5f);
    float fy = __fmaf_rn(__fadd_rn(gy, 1.0f), (float)h / 2.0f, -0.5f);
    float xw = floorf(fx), yn = floorf(fy);
    float we = __fsub_rn(fx, xw), ns = __fsub_rn(fy, yn);
    u64 base = (u64)s * c * hw;
    if (isnan(we) || isnan(ns)) {
        float v = isnan(we) ? we : ns;
        for (u32 ch = 0; ch < c; ++ch) z[base + ch * hw + r] = make_float2(v, v);
        return;
    }
    float e = __fsub_rn(1.0f, we), so = __fsub_rn(1.0f, ns);
    long long ixw = (long long)xw, iyn = (long long)yn;
    bool vw = ixw >= 0 && ixw < w, ve = ixw + 1 >= 0 && ixw + 1 < w;
    bool vn = iyn >= 0 && iyn < h, vs = iyn + 1 >= 0 && iyn + 1 < h;
    float w0 = __fmul_rn(so, e), w1 = __fmul_rn(so, we), w2 = __fmul_rn(ns, e), w3 = __fmul_rn(ns, we);
    long long o0 = iyn * w + ixw;
    for (u32 ch = 0; ch < c; ++ch) {
        const float2* src = x + base + ch * hw;
        float2 t0 = vw && vn ? src[o0] : make_float2(0.0f, 0.0f);
        float2 t1 = ve && vn ? src[o0 + 1] : make_float2(0.0f, 0.0f);
        float2 t2 = vw && vs ? src[o0 + w] : make_float2(0.0f, 0.0f);
        float2 t3 = ve && vs ? src[o0 + w + 1] : make_float2(0.0f, 0.0f);
        float re = __fmaf_rn(t1.x, w1, __fmul_rn(t0.x, w0));
        re = __fmaf_rn(t3.x, w3, __fmaf_rn(t2.x, w2, re));
        float im = __fmaf_rn(t1.y, w1, __fmul_rn(t0.y, w0));
        im = __fmaf_rn(t3.y, w3, __fmaf_rn(t2.y, w2, im));
        z[base + ch * hw + r] = make_float2(re, im);
    }
}

// e^{2 pi i (iy c_h / h + ix c_w / w)}, c = ceil(n / 2): taking it into G makes ifft(G) the
// fftshift of ifft of the unmodulated G, so no permute pass follows the inverse. Exact signs for
// even sizes, float64 phases otherwise.
__device__ __forceinline__ float2 out_shift(u32 iy, u32 ix, u32 h, u32 w) {
    u32 cy = (h + 1) / 2, cx = (w + 1) / 2;
    if (!(h & 1) && !(w & 1)) {
        float sg = ((iy + ix) & 1) ? -1.0f : 1.0f;  // e^{i pi (iy + ix)}
        return make_float2(sg, 0.0f);
    }
    double t = (double)((u64)iy * cy % h) / h + (double)((u64)ix * cx % w) / w;
    double sn, cn;
    sincospi(2.0 * t, &sn, &cn);
    return make_float2((float)cn, (float)sn);
}

// Lines [r0, r1) of the pose's k-space y (FFT order, unnormalised) times s, times each line's
// translation ramp exp(i cst (kx dx + ky dy)), into out in FFT order. `fold`: y is the FFT of the
// ifftshifted image (the rotation path), so the output shift is taken in (`out_shift`); without
// it y is the FFT of x itself and both shifts cancel around the ramp.
extern "C" __global__ void st_rigid_gather(const float2* y, float2* out, const float* tab,
                                           u32 nb, u32 c, u32 h, u32 w, u32 np, u32 per,
                                           u32 r0, u32 r1, float mt, float s, u32 fold) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u32 rows = r1 - r0;
    u64 plane = (u64)rows * w;
    if (i >= (u64)nb * c * plane) return;
    u64 p = i / plane;
    u32 r = (u32)(i % plane), ky = r0 + r / w, kx = r % w;
    u32 smp = (u32)(p / c);
    const float* kxs = tab + w + h;
    const float* kys = tab + 2 * w + h;
    const float* d = tab + 2 * (w + h) + 2 * (u64)nb * np + (u64)smp * per;
    float dx = __fmul_rn(d[ky], mt), dy = __fmul_rn(d[h + ky], mt);
    float phi = __fmul_rn(-6.28318530717958647692f,
                          __fadd_rn(__fmul_rn(kxs[kx], dx), __fmul_rn(kys[ky], dy)));
    float sn, cn;
    sincosf(phi, &sn, &cn);
    u32 iy = sh(ky, h), ix = sh(kx, w);
    u64 at = p * h * w + (u64)iy * w + ix;
    float2 v = cmul(scale2(y[at], s), make_float2(cn, sn));
    out[at] = fold ? cmul(v, out_shift(iy, ix, h, w)) : v;
}

// out[j] = x[j] + z[sh(j)] s: the inverse of noise drawn in FFT order, shifted back as it is added.
extern "C" __global__ void st_add_shifted(const float2* x, const float2* z, float2* out, u32 h,
                                          u32 w, u64 total, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w;
    u32 r = (u32)(i % hw);
    u64 j = i - r + (u64)sh(r / w, h) * w + sh(r % w, w);
    out[i] = add_alpha(x[i], scale2(z[j], s));
}

// Philox4x32-10 (kernels/philox.rs).
__device__ __forceinline__ void philox(u32 c[4], u32 k0, u32 k1) {
    for (int r = 0; r < 10; ++r) {
        if (r > 0) { k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
        u32 hi0 = __umulhi(0xD2511F53u, c[0]), lo0 = 0xD2511F53u * c[0];
        u32 hi1 = __umulhi(0xCD9E8D57u, c[2]), lo1 = 0xCD9E8D57u * c[2];
        u32 n0 = hi1 ^ c[1] ^ k0, n2 = hi0 ^ c[3] ^ k1;
        c[0] = n0; c[1] = lo1; c[2] = n2; c[3] = lo0;
    }
}

// rng/normal.rs: Cephes logf on (0, 1], unfused.
__device__ __forceinline__ float cephes_ln(float x) {
    u32 bits = __float_as_uint(x);
    float m = __uint_as_float((bits & 0x007fffffu) | 0x3f000000u);
    bool small = m < 0.70710678118654752440f;
    float e = (float)((int)(bits >> 23) - 126 - (small ? 1 : 0));
    float v = small ? __fsub_rn(__fadd_rn(m, m), 1.0f) : __fsub_rn(m, 1.0f);
    float z = __fmul_rn(v, v);
    float y = __fsub_rn(__fmul_rn(7.0376836e-2f, v), 1.151461e-1f);
    const float cs[7] = {1.1676999e-1f, -1.2420141e-1f, 1.4249323e-1f, -1.6668058e-1f,
                         2.0000714e-1f, -2.4999994e-1f, 3.333333e-1f};
    for (int k = 0; k < 7; ++k) y = __fadd_rn(__fmul_rn(y, v), cs[k]);
    y = __fmul_rn(__fmul_rn(y, v), z);
    y = __fadd_rn(y, __fmul_rn(-2.1219444e-4f, e));
    y = __fadd_rn(y, __fmul_rn(-0.5f, z));
    return __fadd_rn(__fadd_rn(v, y), __fmul_rn(0.6933594f, e));
}

// rng/normal.rs: (sin, cos) of 2 pi u.
__device__ __forceinline__ void sincos_turns(float u, float* so, float* co) {
    int q = __float2int_rz(__fadd_rn(__fmul_rn(u, 4.0f), 0.5f));
    float x = __fmul_rn(__fsub_rn(u, __fmul_rn((float)q, 0.25f)), 6.28318530717958647692f);
    float z = __fmul_rn(x, x);
    float ps = __fsub_rn(__fmul_rn(__fadd_rn(__fmul_rn(-1.9515296e-4f, z), 8.332161e-3f), z), 1.6666655e-1f);
    float s = __fadd_rn(x, __fmul_rn(__fmul_rn(x, z), ps));
    float pc = __fadd_rn(__fmul_rn(__fsub_rn(__fmul_rn(2.4433157e-5f, z), 1.3887316e-3f), z), 4.1666646e-2f);
    float c = __fadd_rn(__fsub_rn(1.0f, __fmul_rn(0.5f, z)), __fmul_rn(__fmul_rn(z, z), pc));
    if (q & 1) { float t = s; s = c; c = -t; }
    if (q & 2) { s = -s; c = -c; }
    *so = s; *co = c;
}

// Draw i of the stream's float32 normal (domain 9): block i / 4, pair (i % 4) / 2.
__device__ float normal_f32(u32 k0, u32 k1, u64 i) {
    u64 b = i >> 2;
    u32 lane = (u32)(i & 3), p = lane >> 1;
    u32 c[4] = {(u32)b, (u32)(b >> 32), 9u, 0u};
    philox(c, k0, k1);
    const float sc = 5.9604644775390625e-8f;
    float u1 = __fmul_rn((float)(int)((c[2 * p] >> 8) + 1), sc);
    float u2 = __fmul_rn((float)(int)(c[2 * p + 1] >> 8), sc);
    float r = __fsqrt_rn(__fmul_rn(-2.0f, cephes_ln(u1)));
    float s, co;
    sincos_turns(u2, &s, &co);
    return (lane & 1) ? __fmul_rn(r, s) : __fmul_rn(r, co);
}

// Draw i of the stream's float32 uniform (domain 3), for a test against Stream.
extern "C" __global__ void st_draws(float* out, u64 n, u64 seed, u64 start, u32 normal) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    if (normal) { out[i] = normal_f32(k0, k1, start + i); return; }
    u64 j = start + i, b = j >> 2;
    u32 c[4] = {(u32)b, (u32)(b >> 32), 3u, 0u};
    philox(c, k0, k1);
    out[i] = __fmul_rn((float)(c[j & 3] >> 8), 5.9604644775390625e-8f);
}

// Per-sample partial sums of |y s|^2 in float64: grid (RBLK, B), fixed order, no atomics.
extern "C" __global__ void st_sumsq(const float2* y, double* part, u64 per, float s) {
    __shared__ double acc[256];
    u32 blk = blockIdx.x, smp = blockIdx.y;
    const float2* p = y + (u64)smp * per;
    double a = 0.0;
    for (u64 i = (u64)blk * blockDim.x + threadIdx.x; i < per; i += (u64)RBLK * blockDim.x) {
        float2 v = scale2(p[i], s);
        a += (double)v.x * (double)v.x + (double)v.y * (double)v.y;
    }
    acc[threadIdx.x] = a;
    __syncthreads();
    for (u32 k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) acc[threadIdx.x] += acc[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[(u64)smp * RBLK + blk] = acc[0];
}

// sigma[s] = g max(f32(sqrt(sum / per)), lo) (NaN kept), from st_sumsq's partials.
extern "C" __global__ void st_sigma(const double* part, float* sigma, u32 nb, double per, float g,
                                    float lo) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nb) return;
    double t = 0.0;
    for (u32 k = 0; k < RBLK; ++k) t += part[(u64)s * RBLK + k];
    float rms = (float)sqrt(t / per);
    if (rms < lo) rms = lo;
    sigma[s] = __fmul_rn(g, rms);
}

// D44's k-space noise sigma (L w) into z in FFT order (w_c the stream's white pair times `unit`,
// L summed in coil order as kernels/linalg/mix.rs); x + ifft2c of it is the host's result, since
// ifft2c is linear and the k-space RMS is the image RMS.
extern "C" __global__ void st_corr_noise(float2* z, const float2* l, const float* sigma, u32 nb,
                                         u32 c, u32 h, u32 w, u64 seed, u64 stride, u64 off_re,
                                         u64 off_im, float unit) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= (u64)nb * hw) return;
    u32 smp = (u32)(i / hw), r = (u32)(i % hw);
    u64 q = (u64)ush(r / w, h) * w + ush(r % w, w);
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    float2 wn[64];
    for (u32 ch = 0; ch < c; ++ch) {
        u64 j = (u64)smp * stride + (u64)ch * hw + q;
        float2 n = make_float2(normal_f32(k0, k1, j + off_re), normal_f32(k0, k1, j + off_im));
        wn[ch] = add_alpha(make_float2(0.0f, 0.0f), mul_real(mul_real(n, unit), 1.0f));
    }
    float g = sigma[smp];
    for (u32 k = 0; k < c; ++k) {
        float ar = 0.0f, ai = 0.0f;
        for (u32 ch = 0; ch < c; ++ch) {
            float2 m = l[k * c + ch], v = wn[ch];
            ar = __fadd_rn(ar, __fsub_rn(__fmul_rn(m.x, v.x), __fmul_rn(m.y, v.y)));
            ai = __fadd_rn(ai, __fadd_rn(__fmul_rn(m.x, v.y), __fmul_rn(m.y, v.x)));
        }
        z[((u64)smp * c + k) * hw + r] = mul_real(make_float2(ar, ai), g);
    }
}
