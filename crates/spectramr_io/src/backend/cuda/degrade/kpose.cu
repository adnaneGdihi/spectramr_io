// Per-line pose plans on device batches (cuda/kpose.rs, degrade/poses.rs): a pose is rendered
// from the image (pz_render), transformed, and its lines gathered into the k-space (pz_gather).
// Every grid and tap is the host's float32 expression in its order (no contraction), so a pose
// is bitwise the host's; the pulse samples with gs_eval and the others with gs_slab
// (runtime/interp.cuh). tab: lines[h], bx[w], by[h], then env[h w] (pulse), fy[h], fx[w],
// region[B][6] (region) or cy[h], cx[w], eps[poses][B][2] (drift).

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
        dst[i] = gs_eval(p, 1, h, w, __fadd_rn(gx, __fmul_rn(disp, gx)),
                         __fadd_rn(gy, __fmul_rn(disp, gy)), 1, 1);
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
    dst[i] = gs_slab(p, 1, h, w, gx, gy, mode == 2);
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
