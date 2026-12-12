// D65 pi_residual_aliasing on device batches (sense.cu's solve): the smooth eps field of each
// (sample, coil) (degrade/smooth.rs, four modes), its unit peak, the unfolding difference
// m' - m of every aliased set and the residual x + S_c (m' - m).

// field[q][p] = sum over the plane's four modes of cos(pi (fy y + fx x) + phase), each mode by
// angle addition in float64 (rt_sincos_d, smooth.rs's sincos_f64) and rounded once: a float32 argument to cosf
// is off by its own rounding (~7 ulp of the peak), which SENSE at R = 10 amplifies past 2e-5.
extern "C" __global__ void sn_field(const float* modes, const float* ys, const float* xs,
                                    float* field, u64 total, u32 h, u32 w) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, q = i / hw;
    u32 p = (u32)(i % hw);
    double y = (double)ys[p / w], x = (double)xs[p % w], pi = (double)3.14159265358979323846f;
    float v = 0.0f;
    const float* m = modes + 16 * q;
    for (int k = 0; k < 4; ++k) {
        const float* f = m + 4 * k;
        double sa, ca, sb, cb;
        rt_sincos_d(__dmul_rn(pi, __dmul_rn((double)f[2], x)), &sa, &ca);
        rt_sincos_d(__dadd_rn(__dmul_rn(pi, __dmul_rn((double)f[1], y)), (double)f[3]), &sb, &cb);
        v = __fadd_rn(v, __double2float_rn(__dsub_rn(__dmul_rn(ca, cb), __dmul_rn(sa, sb))));
    }
    field[i] = v;
}

// top[q] = max |field[q]| floored at FLT_MIN (`peak_abs`; NaN stays NaN): one block per plane.
extern "C" __global__ void sn_peak(const float* field, float* top, u32 hw) {
    __shared__ float sm[256];
    const float* f = field + (u64)blockIdx.x * hw;
    float m = 0.0f;
    bool nan = false;
    for (u32 p = threadIdx.x; p < hw; p += blockDim.x) {
        float a = fabsf(f[p]);
        nan |= isnan(a);
        m = fmaxf(m, a);
    }
    sm[threadIdx.x] = nan ? RT_NAN_F : m;
    __syncthreads();
    for (u32 o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            float a = sm[threadIdx.x], b = sm[threadIdx.x + o];
            sm[threadIdx.x] = (isnan(a) || isnan(b)) ? RT_NAN_F : fmaxf(a, b);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float v = sm[0];
        top[blockIdx.x] = (isnan(v) || v >= 1.17549435082228750797e-38f) ? v
                                                                          : 1.17549435082228750797e-38f;
    }
}

// dm[s, y, x] = m' - m for every member y of the set (y0, x): m unfolds the aliased coil values
// with E = S, m' with E' = S (1 + amp field / top).
__device__ void sn_unfold_body(const void* maps, u32 dbl, u32 mb, const double* psi,
                               const float* field, const float* top, const float2* x, float2* dm,
                               int* status, u32 c, u32 h, u32 w, u32 r, u32 sets, float amp, u64 t,
                               dc* e, dc* ep, dc* tt, dc* y, dc* u, dc* a, dc* ld, dc* wk, dc* ai,
                               dc* rhs, dc* m, dc* mp) {
    u32 xi = (u32)(t % w), y0 = (u32)((t / w) % sets);
    u64 s = t / ((u64)sets * w), hw = (u64)h * w;
    u64 sm = mb ? s : 0;
    for (u32 k = 0; k < c; ++k) {
        u64 plane = (s * c + k) * hw, mplane = (sm * c + k) * hw;
        float tp = top[s * c + k];
        float2 sum = make_float2(0.0f, 0.0f);
        for (u32 j = 0; j < r; ++j) {
            u32 yy = y0 + j * sets, yr = min(yy, h - 1);
            dc v = sn_map(maps, dbl, mplane + (u64)yr * w + xi);
            float g = __fmul_rn(amp, __fdiv_rn(field[plane + (u64)yr * w + xi], tp));
            double gain = (double)__fadd_rn(1.0f, g);
            e[k * r + j] = v;
            ep[k * r + j] = dc_mk(__dmul_rn(v.re, gain), __dmul_rn(v.im, gain));
            float2 z = yy < h ? x[plane + (u64)yy * w + xi] : make_float2(0.0f, 0.0f);
            sum = make_float2(__fadd_rn(sum.x, z.x), __fadd_rn(sum.y, z.y));
        }
        y[k] = dc_mk((double)sum.x, (double)sum.y);
    }
    sn_weigh(psi, y, c, 1, u);
    int bad = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const dc* ee = pass ? ep : e;
        dc* out = pass ? mp : m;
        bad |= sn_normal(ee, psi, c, r, tt, a, wk, ld, ai);
        for (u32 j = 0; j < r; ++j) {
            dc acc = dc_mk(0.0, 0.0);
            for (u32 k = 0; k < c; ++k) acc = dc_add(acc, dc_mul(dc_conj(ee[k * r + j]), u[k]));
            rhs[j] = acc;
        }
        for (u32 j = 0; j < r; ++j) {
            dc acc = dc_mk(0.0, 0.0);
            for (u32 k = 0; k < r; ++k) acc = dc_add(acc, dc_mul(ai[j * r + k], rhs[k]));
            out[j] = acc;
        }
    }
    if (bad) status[s] = 1;
    for (u32 j = 0; j < r; ++j) {
        u32 yy = y0 + j * sets;
        if (yy >= h) continue;
        dc d = dc_sub(mp[j], m[j]);
        dm[s * hw + (u64)yy * w + xi] = make_float2(__double2float_rn(d.re), __double2float_rn(d.im));
    }
}

extern "C" __global__ void sn_unfold(const void* maps, u32 dbl, u32 mb, const double* psi,
                                     const float* field, const float* top, const float2* x,
                                     float2* dm, int* status, u32 nb, u32 c, u32 h, u32 w, u32 r,
                                     u32 sets, float amp) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)nb * sets * w) return;
    dc e[SN_MAXC * SN_MAXR], ep[SN_MAXC * SN_MAXR], tt[SN_MAXC * SN_MAXR], y[SN_MAXC], u[SN_MAXC];
    dc a[SN_MAXR * SN_MAXR], ld[SN_MAXR * SN_MAXR], wk[SN_MAXR * SN_MAXR], ai[SN_MAXR * SN_MAXR];
    dc rhs[SN_MAXR], m[SN_MAXR], mp[SN_MAXR];
    sn_unfold_body(maps, dbl, mb, psi, field, top, x, dm, status, c, h, w, r, sets, amp, t, e, ep,
                   tt, y, u, a, ld, wk, ai, rhs, m, mp);
}

// Any C and R: sets t0 .. t0 + tn, each thread's arrays in `scr` (3CR + 2C + 4R^2 + 3R).
extern "C" __global__ void sn_unfold_g(const void* maps, u32 dbl, u32 mb, const double* psi,
                                       const float* field, const float* top, const float2* x,
                                       float2* dm, int* status, u32 nb, u32 c, u32 h, u32 w, u32 r,
                                       u32 sets, float amp, dc* scr, u64 t0, u64 tn) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tn) return;
    u64 cr = (u64)c * r, rr = (u64)r * r;
    dc* e = scr + i * (3 * cr + 2 * (u64)c + 4 * rr + 3 * (u64)r);
    dc* y = e + 3 * cr;
    dc* q = y + 2 * (u64)c;
    dc* v = q + 4 * rr;
    sn_unfold_body(maps, dbl, mb, psi, field, top, x, dm, status, c, h, w, r, sets, amp, t0 + i, e,
                   e + cr, e + 2 * cr, y, y + c, q, q + rr, q + 2 * rr, q + 3 * rr, v, v + r,
                   v + 2 * r);
}

// out = x + to32(S_c) dm per coil (complex64 product, parts added).
extern "C" __global__ void sn_piadd(const float2* x, float2* out, const void* maps, u32 dbl,
                                    u32 mb, const float2* dm, u64 total, u32 c, u32 hw) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / ((u64)c * hw);
    u32 p = (u32)(i % hw);
    dc m = sn_map(maps, dbl, mb ? i : i % ((u64)c * hw));
    float2 sv = make_float2(__double2float_rn(m.re), __double2float_rn(m.im));
    float2 d = dm[s * hw + p], z = x[i];
    float re = __fsub_rn(__fmul_rn(sv.x, d.x), __fmul_rn(sv.y, d.y));
    float im = __fadd_rn(__fmul_rn(sv.x, d.y), __fmul_rn(sv.y, d.x));
    out[i] = make_float2(__fadd_rn(z.x, re), __fadd_rn(z.y, im));
}
