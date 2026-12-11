// Per-line pose plans on device batches (cuda/kpose.rs, degrade/poses.rs): a pose is rendered
// from the image (pz_render), transformed, and its lines gathered into the k-space (pz_gather).
// Every grid and tap is the host's float32 expression in its order (no contraction), so a pose
// is bitwise the host's. tab: lines[h], bx[w], by[h], then env[h w] (pulse), fy[h], fx[w],
// region[B][6] (region) or cy[h], cx[w], eps[poses][B][2] (drift).

// torch's 3-D source index (`source_scalar`, align_corners true): border clamp with std::min/max
// (a NaN clamps to n - 1), then -100 for a non-finite or out-of-int value.
__device__ __forceinline__ float pz_src3(float g, u32 n, bool border) {
    float nf = (float)n;
    float x = __fmul_rn(__fdiv_rn(__fadd_rn(g, 1.0f), 2.0f), __fsub_rn(nf, 1.0f));
    if (border) {
        float lo = x < 0.0f ? 0.0f : x;
        float hi = __fsub_rn(nf, 1.0f);
        x = lo < hi ? lo : hi;
    }
    if (!isfinite(x) || x > 2147483648.0f || x < -2147483648.0f) return -100.0f;
    return x;
}

// The one-slice slab (D = 1, z = -1) sampled trilinearly at (gx, gy): torch's corner order, each
// in-bounds tap added to 0 as a rounded product; the z = 1 corners are outside the slab.
__device__ __forceinline__ float2 pz_slab(const float2* p, u32 h, u32 w, float gx, float gy,
                                          bool border) {
    float x = pz_src3(gx, w, border), y = pz_src3(gy, h, border);
    long long x0 = (long long)floorf(x), y0 = (long long)floorf(y);
    float wx = __fsub_rn((float)(x0 + 1), x), ex = __fsub_rn(x, (float)x0);
    float ny = __fsub_rn((float)(y0 + 1), y), sy = __fsub_rn(y, (float)y0);
    long long cx[4] = {x0, x0 + 1, x0, x0 + 1}, cy[4] = {y0, y0, y0 + 1, y0 + 1};
    float wt[4] = {__fmul_rn(wx, ny), __fmul_rn(ex, ny), __fmul_rn(wx, sy), __fmul_rn(ex, sy)};
    float re = 0.0f, im = 0.0f;
    for (int k = 0; k < 4; ++k) {
        if (cx[k] < 0 || cx[k] >= w || cy[k] < 0 || cy[k] >= h) continue;
        float2 v = p[cy[k] * w + cx[k]];
        float t = __fmul_rn(wt[k], 1.0f);  // the tz = 1 factor, exact
        re = __fadd_rn(re, __fmul_rn(v.x, t));
        im = __fadd_rn(im, __fmul_rn(v.y, t));
    }
    return make_float2(re, im);
}

// torch's 2-D bilinear tap set (grid_sample_rows.rs `Taps2`), align_corners true, border.
__device__ __forceinline__ float2 pz_bilin(const float2* p, u32 h, u32 w, float gx, float gy) {
    float fx = __fmul_rn(__fadd_rn(gx, 1.0f), __fsub_rn((float)w, 1.0f) / 2.0f);
    float fy = __fmul_rn(__fadd_rn(gy, 1.0f), __fsub_rn((float)h, 1.0f) / 2.0f);
    fx = fminf(fmaxf(fx, 0.0f), __fsub_rn((float)w, 1.0f));
    fy = fminf(fmaxf(fy, 0.0f), __fsub_rn((float)h, 1.0f));
    float xw = floorf(fx), yn = floorf(fy);
    float we = __fsub_rn(fx, xw), ns = __fsub_rn(fy, yn);
    if (isnan(we) || isnan(ns)) {
        float v = isnan(we) ? we : ns;
        return make_float2(v, v);
    }
    float e = __fsub_rn(1.0f, we), so = __fsub_rn(1.0f, ns);
    long long ix = (long long)xw, iy = (long long)yn;
    bool vw = ix >= 0 && ix < w, ve = ix + 1 >= 0 && ix + 1 < w;
    bool vn = iy >= 0 && iy < h, vs = iy + 1 >= 0 && iy + 1 < h;
    float w0 = __fmul_rn(so, e), w1 = __fmul_rn(so, we), w2 = __fmul_rn(ns, e), w3 = __fmul_rn(ns, we);
    long long o = iy * w + ix;
    float2 z = make_float2(0.0f, 0.0f);
    float2 t0 = vw && vn ? p[o] : z, t1 = ve && vn ? p[o + 1] : z;
    float2 t2 = vw && vs ? p[o + w] : z, t3 = ve && vs ? p[o + w + 1] : z;
    float re = __fmaf_rn(t1.x, w1, __fmul_rn(t0.x, w0));
    re = __fmaf_rn(t3.x, w3, __fmaf_rn(t2.x, w2, re));
    float im = __fmaf_rn(t1.y, w1, __fmul_rn(t0.y, w0));
    im = __fmaf_rn(t3.y, w3, __fmaf_rn(t2.y, w2, im));
    return make_float2(re, im);
}

__device__ __forceinline__ float pz_term(u32 n, float f, float centre, float semi) {
    if (n == 1) return 0.0f;
    float t = __fdiv_rn(__fsub_rn(__fmul_rn(f, 2.0f), centre), semi);
    return __fmul_rn(t, t);
}

// Pose `a` of every plane of x into dst: mode 0 pulse (a: the pose's amplitude), 1 scale (a: f,
// ap_pe), 2 region (a: peak; vy, vx), 3 drift (ap_pe: the pose; zeros padding).
extern "C" __global__ void pz_render(const float2* x, float2* dst, const float* tab, u32 c,
                                     u32 h, u32 w, u64 total, u32 mode, float a, u32 ap_pe,
                                     float vy, float vx) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, plane = i / hw;
    u32 r = (u32)(i % hw), yy = r / w, xx = r % w;
    const float* bx = tab + h;
    const float* by = bx + w;
    const float2* p = x + plane * hw;
    float gx = bx[xx], gy = by[yy];
    if (mode == 0) {
        float disp = __fmul_rn(a, by[h + r]);
        dst[i] = pz_bilin(p, h, w, __fadd_rn(gx, __fmul_rn(disp, gx)),
                          __fadd_rn(gy, __fmul_rn(disp, gy)));
        return;
    }
    float dy = 0.0f, dx = 0.0f;
    if (mode == 1) {
        u32 n = ap_pe ? h : w, at = ap_pe ? yy : xx;
        float d = __fmul_rn(__fsub_rn((float)at, (float)(n / 2)), a);
        if (ap_pe) dy = d; else dx = d;
    } else if (mode == 3) {
        const float* cy = by + h;
        const float* cx = cy + h;
        u64 nb = total / (hw * c);
        const float* e = cx + w + 2 * ((u64)ap_pe * nb + plane / c);
        dy = __fmul_rn(e[0], cy[yy]);
        dx = __fmul_rn(e[1], cx[xx]);
    } else {
        const float* fy = by + h;
        const float* fx = fy + h;
        const float* rg = fx + w + 6 * (plane / c);
        float ty = pz_term(h, fy[yy], rg[0], rg[1]), tx = pz_term(w, fx[xx], rg[2], rg[3]);
        float one = __fsub_rn(1.0f, __fadd_rn(__fadd_rn(0.0f, ty), tx));
        float bump = one < 0.0f ? 0.0f : one;
        float m = __fmul_rn(__fmul_rn(bump, bump), a);
        dy = __fdiv_rn(__fmul_rn(m, rg[4]), vy);
        dx = __fdiv_rn(__fmul_rn(m, rg[5]), vx);
    }
    // slab_grid: linspace + ((2 d) / max(n - 1, 1)) [n > 1].
    float sx = (float)(w > 1 ? w - 1 : 1), sy = (float)(h > 1 ? h - 1 : 1);
    float mx = w > 1 ? 1.0f : 0.0f, my = h > 1 ? 1.0f : 0.0f;
    gx = __fadd_rn(gx, __fmul_rn(__fdiv_rn(__fmul_rn(2.0f, dx), sx), mx));
    gy = __fadd_rn(gy, __fmul_rn(__fdiv_rn(__fmul_rn(2.0f, dy), sy), my));
    dst[i] = pz_slab(p, h, w, gx, gy, mode == 2);
}

// The lines of pose `pose` (lines[ky] == pose, ky the centred index of FFT row r) from the
// unnormalised FFT y into k, times s.
extern "C" __global__ void pz_gather(const float2* y, float2* k, const float* lines, u32 pose,
                                     u32 h, u32 w, u64 total, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 ky = ush((u32)(i % ((u64)h * w)) / w, h);
    if ((u32)lines[ky] == pose) k[i] = scale2(y[i], s);
}
