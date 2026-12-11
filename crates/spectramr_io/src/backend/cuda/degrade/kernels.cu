// Degrade-stage kernels, compiled by NVRTC at run time; conventions are degrade/'s.
// Every float operation the host rounds is written with an explicit-rounding intrinsic, so no
// contraction moves a value off the host's: the draws and the bilinear taps are bitwise.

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

// |z| correctly rounded (hypot_cr, the host's exact::hypotf).
extern "C" __global__ void st_abs(const float2* src, float* dst, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = hypot_cr(src[i].x, src[i].y);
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
// (grid_sample_rows.rs `Taps2`) at FFT-order position (iy, ix) of sample s in pose `pose`.
// tab: bx[w], by[h], kx[w], ky[h], cs[B * np * 2], d[B * per].
__device__ __forceinline__ float2 rigid_px(const float2* src, const float* tab, u32 s, u32 np,
                                           u32 pose, u32 h, u32 w, u32 iy, u32 ix) {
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
    if (isnan(we) || isnan(ns)) {
        float v = isnan(we) ? we : ns;
        return make_float2(v, v);
    }
    float e = __fsub_rn(1.0f, we), so = __fsub_rn(1.0f, ns);
    long long ixw = (long long)xw, iyn = (long long)yn;
    bool vw = ixw >= 0 && ixw < w, ve = ixw + 1 >= 0 && ixw + 1 < w;
    bool vn = iyn >= 0 && iyn < h, vs = iyn + 1 >= 0 && iyn + 1 < h;
    float w0 = __fmul_rn(so, e), w1 = __fmul_rn(so, we), w2 = __fmul_rn(ns, e), w3 = __fmul_rn(ns, we);
    long long o0 = iyn * w + ixw;
    float2 t0 = vw && vn ? src[o0] : make_float2(0.0f, 0.0f);
    float2 t1 = ve && vn ? src[o0 + 1] : make_float2(0.0f, 0.0f);
    float2 t2 = vw && vs ? src[o0 + w] : make_float2(0.0f, 0.0f);
    float2 t3 = ve && vs ? src[o0 + w + 1] : make_float2(0.0f, 0.0f);
    float re = __fmaf_rn(t1.x, w1, __fmul_rn(t0.x, w0));
    re = __fmaf_rn(t3.x, w3, __fmaf_rn(t2.x, w2, re));
    float im = __fmaf_rn(t1.y, w1, __fmul_rn(t0.y, w0));
    im = __fmaf_rn(t3.y, w3, __fmaf_rn(t2.y, w2, im));
    return make_float2(re, im);
}

// One pose of every plane rendered in FFT order, row-major across planes: r[iy][plane][ix], so
// the pose's column DFT is one GEMM `F[rows] . r` with the planes side by side (`ops::rigid`).
// The rotation path's column DFT with each pose rendered on the fly, never stored: for a run
// (r0, r1, pose) of lines, t[iy][ix] = sum_y z[y][ix] tw[iy y mod h], z the pose's rendering in
// FFT order and iy = sh(ky) for ky in [r0, r1). One row FFT then completes every line's 2-D DFT
// from its own pose, so a pose costs 1/np of a column transform instead of a full 2-D one.
// Block: RC_T columns of one plane (x) by one run (y); thread: RK rows by 2 columns.
#define RC_T 32
#define RY 16
#define RK 5
#define RKG 8
__device__ __forceinline__ float2 cfma(float2 z, float2 t, float2 a) {
    return make_float2(fmaf(z.x, t.x, fmaf(-z.y, t.y, a.x)), fmaf(z.x, t.y, fmaf(z.y, t.x, a.y)));
}
extern "C" __global__ void st_rigid_cols(const float2* x, float2* t, const float* tab,
                                         const float2* tw, const float* runs, u32 c, u32 h,
                                         u32 w, u32 np) {
    __shared__ float2 zs[RY][RC_T];
    __shared__ float2 ws[RKG * RK][RY];
    u32 tiles = (w + RC_T - 1) / RC_T;
    u32 plane = blockIdx.x / tiles, x0 = (blockIdx.x % tiles) * RC_T, s = plane / c;
    const float* run = runs + 3 * blockIdx.y;
    u32 r0 = (u32)run[0], r1 = (u32)run[1], pose = (u32)run[2];
    const float2* src = x + (u64)plane * h * w;
    u32 cg = threadIdx.x % 16, kg = threadIdx.x / 16;
    for (u32 k0 = r0; k0 < r1; k0 += RKG * RK) {
        float2 acc[RK][2];
        for (u32 i = 0; i < RK; ++i) acc[i][0] = acc[i][1] = make_float2(0.0f, 0.0f);
        for (u32 y0 = 0; y0 < h; y0 += RY) {
            __syncthreads();
            for (u32 q = threadIdx.x; q < RY * RC_T; q += blockDim.x) {
                u32 y = y0 + q / RC_T, xc = x0 + q % RC_T;
                zs[q / RC_T][q % RC_T] = y < h && xc < w
                    ? rigid_px(src, tab, s, np, pose, h, w, y, xc) : make_float2(0.0f, 0.0f);
            }
            for (u32 q = threadIdx.x; q < RKG * RK * RY; q += blockDim.x) {
                u32 ky = k0 + q / RY, y = y0 + q % RY;
                ws[q / RY][q % RY] = ky < r1 && y < h
                    ? tw[(u64)sh(ky, h) * y % h] : make_float2(0.0f, 0.0f);
            }
            __syncthreads();
            u32 ny = h - y0 < RY ? h - y0 : RY;
            for (u32 yy = 0; yy < ny; ++yy) {
                float2 z0 = zs[yy][cg], z1 = zs[yy][cg + 16];
#pragma unroll
                for (u32 i = 0; i < RK; ++i) {
                    float2 tv = ws[kg + RKG * i][yy];
                    acc[i][0] = cfma(z0, tv, acc[i][0]);
                    acc[i][1] = cfma(z1, tv, acc[i][1]);
                }
            }
        }
        for (u32 i = 0; i < RK; ++i) {
            u32 ky = k0 + kg + RKG * i;
            if (ky >= r1) continue;
            u64 row = ((u64)plane * h + sh(ky, h)) * w;
            if (x0 + cg < w) t[row + x0 + cg] = acc[i][0];
            if (x0 + cg + 16 < w) t[row + x0 + cg + 16] = acc[i][1];
        }
    }
}

// Grid: x tiles one row, y strides over the (iy, plane) rows; 32-bit indices (checked on the host).
extern "C" __global__ void st_rigid_render(const float2* x, float2* r, const float* tab, u32 nb,
                                           u32 c, u32 h, u32 w, u32 np, u32 pose) {
    u32 ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= w) return;
    u32 planes = nb * c;
    for (u32 q = blockIdx.y; q < planes * h; q += gridDim.y) {
        u32 iy = q / planes, plane = q - iy * planes;
        r[(u64)q * w + ix] = rigid_px(x + (u64)plane * h * w, tab, plane / c, np, pose, h, w, iy, ix);
    }
}

// The unnormalised forward DFT matrix f[iy][y] = tw[iy y mod h] (`tw` from the host, float64
// phases rounded once), the GEMM's left factor.
extern "C" __global__ void st_dft_matrix(const float2* tw, float2* f, u32 h) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)h * h) return;
    u64 iy = i / h, y = i % h;
    f[i] = tw[(iy * y) % h];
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
                                           u32 r0, u32 r1, float mt, float s, u32 fold,
                                           u32 rowmaj) {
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
    // `rowmaj`: y is r[iy][plane][ix] (the rotation path's GEMM layout), else plane-major.
    u64 yat = rowmaj ? ((u64)iy * nb * c + p) * w + ix : at;
    float2 v = cmul(scale2(y[yat], s), make_float2(cn, sn));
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
