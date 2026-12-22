// D64 gfactor_noise and D65 pi_residual_aliasing on device batches (cuda/degrade/sense.rs): the
// seeded coil maps, the smooth eps fields and the float64 SENSE solve of every aliased set
// (coils/sense.rs), one thread per (sample, set, column), in the host's order of operations with
// explicit rounding (no contraction). `inv` is kernels/linalg/inv.rs's Gauss-Jordan with its pivot
// rule (largest |re| + |im|, the last of equals, by total order); a zero or NaN pivot, where the host
// raises, writes status code 1 for the item. Maps are float32 (seeded) or float64 (`coil_maps`,
// batch 1 or B); `psi` is Psi^-1 (C x C, float64) or null for the identity.

#define SN_MAXC 32
#define SN_MAXR 8

struct dc { double re, im; };
__device__ __forceinline__ dc dc_mk(double a, double b) { dc z; z.re = a; z.im = b; return z; }
__device__ __forceinline__ dc dc_add(dc a, dc b) {
    return dc_mk(__dadd_rn(a.re, b.re), __dadd_rn(a.im, b.im));
}
__device__ __forceinline__ dc dc_sub(dc a, dc b) {
    return dc_mk(__dsub_rn(a.re, b.re), __dsub_rn(a.im, b.im));
}
__device__ __forceinline__ dc dc_mul(dc a, dc b) {
    return dc_mk(__dsub_rn(__dmul_rn(a.re, b.re), __dmul_rn(a.im, b.im)),
                 __dadd_rn(__dmul_rn(a.re, b.im), __dmul_rn(a.im, b.re)));
}
__device__ __forceinline__ dc dc_conj(dc a) { return dc_mk(a.re, -a.im); }
__device__ __forceinline__ dc dc_div(dc a, dc b) {
    double n = __dadd_rn(__dmul_rn(b.re, b.re), __dmul_rn(b.im, b.im));
    return dc_mk(__ddiv_rn(__dadd_rn(__dmul_rn(a.re, b.re), __dmul_rn(a.im, b.im)), n),
                 __ddiv_rn(__dsub_rn(__dmul_rn(a.im, b.re), __dmul_rn(a.re, b.im)), n));
}
__device__ __forceinline__ long long sn_total(double v) {
    long long b = __double_as_longlong(v);
    return b ^ (long long)(((unsigned long long)(b >> 63)) >> 1);
}

// a (r x r) -> out = a^-1 by Gauss-Jordan; w is scratch.
__device__ int sn_inv(const dc* a, int r, dc* w, dc* out) {
    int bad = 0;
    for (int i = 0; i < r * r; ++i) { w[i] = a[i]; out[i] = dc_mk(0.0, 0.0); }
    for (int i = 0; i < r; ++i) out[i * r + i] = dc_mk(1.0, 0.0);
    for (int k = 0; k < r; ++k) {
        int p = k;
        long long best = sn_total(__dadd_rn(fabs(w[k * r + k].re), fabs(w[k * r + k].im)));
        for (int i = k + 1; i < r; ++i) {
            long long ki = sn_total(__dadd_rn(fabs(w[i * r + k].re), fabs(w[i * r + k].im)));
            if (ki >= best) { p = i; best = ki; }
        }
        dc pv = w[p * r + k];
        bad |= (pv.re == 0.0 && pv.im == 0.0) || isnan(pv.re) || isnan(pv.im);
        if (p != k) {
            for (int j = 0; j < r; ++j) {
                dc t = w[p * r + j]; w[p * r + j] = w[k * r + j]; w[k * r + j] = t;
                t = out[p * r + j]; out[p * r + j] = out[k * r + j]; out[k * r + j] = t;
            }
        }
        dc inv = dc_div(dc_mk(1.0, 0.0), w[k * r + k]);
        for (int j = 0; j < r; ++j) {
            w[k * r + j] = dc_mul(w[k * r + j], inv);
            out[k * r + j] = dc_mul(out[k * r + j], inv);
        }
        for (int i = 0; i < r; ++i) {
            if (i == k) continue;
            dc f = w[i * r + k];
            for (int j = 0; j < r; ++j) {
                dc wk = w[k * r + j], ok = out[k * r + j];
                w[i * r + j] = dc_sub(w[i * r + j], dc_mul(f, wk));
                out[i * r + j] = dc_sub(out[i * r + j], dc_mul(f, ok));
            }
        }
    }
    return bad;
}

// Psi^-1 v for a C-vector (the host's `weigh`; `psi` null is the identity).
__device__ void sn_weigh(const double* psi, const dc* v, int c, int stride, dc* out) {
    for (int i = 0; i < c; ++i) {
        if (!psi) { out[i * stride] = v[i * stride]; continue; }
        dc s = dc_mk(0.0, 0.0);
        for (int k = 0; k < c; ++k)
            s = dc_add(s, dc_mk(__dmul_rn(v[k * stride].re, psi[i * c + k]),
                                __dmul_rn(v[k * stride].im, psi[i * c + k])));
        out[i * stride] = s;
    }
}

// Coil k of map sample `sm` at pixel `at` as float64 (float32 seeded maps, or float64 given).
__device__ __forceinline__ dc sn_map(const void* maps, u32 dbl, u64 at) {
    if (dbl) return dc_mk(((const double*)maps)[2 * at], ((const double*)maps)[2 * at + 1]);
    float2 v = ((const float2*)maps)[at];
    return dc_mk((double)v.x, (double)v.y);
}

// T = Psi^-1 E, A = E^H T, A_l = A + 1e-6 mean(Re diag A) I, ai = A_l^-1; e and t are C x R.
// Returns 1 on a singular A_l.
__device__ int sn_normal(const dc* e, const double* psi, int c, int r, dc* t, dc* a, dc* w, dc* ld,
                         dc* ai) {
    for (int j = 0; j < r; ++j) sn_weigh(psi, e + j, c, r, t + j);
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < r; ++j) {
            dc s = dc_mk(0.0, 0.0);
            for (int k = 0; k < c; ++k) s = dc_add(s, dc_mul(dc_conj(e[k * r + i]), t[k * r + j]));
            a[i * r + j] = s;
        }
    double tr = 0.0;
    for (int i = 0; i < r; ++i) tr = __dadd_rn(tr, a[i * r + i].re);
    double load = __ddiv_rn(__dmul_rn(1e-6, tr), (double)r);
    for (int i = 0; i < r * r; ++i) ld[i] = a[i];
    for (int i = 0; i < r; ++i) ld[i * r + i].re = __dadd_rn(ld[i * r + i].re, load);
    return sn_inv(ld, r, w, ai);
}

// Coil c of sample s at pixel p from its lobe (lobe[8]: centre, width, tilt, phi0).
extern "C" __global__ void sn_maps(const float* lobe, const float* ys, const float* xs,
                                   float2* maps, u64 total, u32 h, u32 w) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, q = i / hw;
    u32 p = (u32)(i % hw);
    const float* l = lobe + 8 * q;
    float y = ys[p / w], x = xs[p % w];
    float w2 = __fmul_rn(2.0f, __fmul_rn(l[3], l[3]));
    float rz = __fmul_rn(l[0], l[0]);
    float dy = __fsub_rn(y, l[1]), dx = __fsub_rn(x, l[2]);
    float r2 = __fadd_rn(__fadd_rn(rz, __fmul_rn(dy, dy)), __fmul_rn(dx, dx));
    float amp = exp_f32(__fdiv_rn(-r2, w2));
    float s = __fadd_rn(__fadd_rn(__fmul_rn(l[4], 0.0f), __fmul_rn(l[5], y)), __fmul_rn(l[6], x));
    float ph = __fadd_rn(__fmul_rn(3.14159265358979323846f, s), l[7]);
    float sn, cs;
    rt_sincos(ph, &sn, &cs);
    maps[i] = make_float2(__fmul_rn(amp, cs), __fmul_rn(amp, sn));
}

// The maps of each (sample, pixel) over unit root-sum-of-squares, floored at FLT_MIN.
extern "C" __global__ void sn_rss(float2* maps, u32 nb, u32 c, u32 hw) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)nb * hw) return;
    u64 s = t / hw, p = t % hw;
    float r = 0.0f;
    for (u32 k = 0; k < c; ++k) {
        float2 v = maps[(s * c + k) * hw + p];
        float a = hypot_cr(v.x, v.y);
        r = k == 0 ? __fmul_rn(a, a) : __fadd_rn(r, __fmul_rn(a, a));
    }
    float q = __fsqrt_rn(r);
    q = q < 1.17549435082228750797e-38f ? 1.17549435082228750797e-38f : q;
    for (u32 k = 0; k < c; ++k) {
        u64 at = (s * c + k) * hw + p;
        float2 v = maps[at];
        maps[at] = make_float2(__fdiv_rn(v.x, q), __fdiv_rn(v.y, q));
    }
}

// gfactor of set `t` (sample, set, column): sqrt(max(0, Re [A_l^-1]_jj Re A_jj)) into g (B, H, W).
__device__ void sn_gf_body(const void* maps, u32 dbl, u32 mb, const double* psi, float* g,
                           int* status, u32 c, u32 h, u32 w, u32 r, u32 sets, u64 t, dc* e, dc* tt,
                           dc* a, dc* ld, dc* wk, dc* ai) {
    u32 x = (u32)(t % w), y0 = (u32)((t / w) % sets);
    u64 s = t / ((u64)sets * w), hw = (u64)h * w;
    u64 sm = mb ? s : 0;
    for (u32 k = 0; k < c; ++k)
        for (u32 j = 0; j < r; ++j) {
            u32 y = min(y0 + j * sets, h - 1);
            e[k * r + j] = sn_map(maps, dbl, (sm * c + k) * hw + (u64)y * w + x);
        }
    if (sn_normal(e, psi, c, r, tt, a, wk, ld, ai)) status[s] = 1;
    for (u32 j = 0; j < r; ++j) {
        u32 y = y0 + j * sets;
        if (y >= h) continue;
        double g2 = __dmul_rn(ai[j * r + j].re, a[j * r + j].re);
        g[s * hw + (u64)y * w + x] = __double2float_rn(__dsqrt_rn(g2 < 0.0 ? 0.0 : g2));
    }
}

extern "C" __global__ void sn_gfactor(const void* maps, u32 dbl, u32 mb, const double* psi,
                                      float* g, int* status, u32 nb, u32 c, u32 h, u32 w, u32 r,
                                      u32 sets) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)nb * sets * w) return;
    dc e[SN_MAXC * SN_MAXR], tt[SN_MAXC * SN_MAXR], a[SN_MAXR * SN_MAXR], ld[SN_MAXR * SN_MAXR],
        wk[SN_MAXR * SN_MAXR], ai[SN_MAXR * SN_MAXR];
    sn_gf_body(maps, dbl, mb, psi, g, status, c, h, w, r, sets, t, e, tt, a, ld, wk, ai);
}

// Any C and R: sets t0 .. t0 + tn, each thread's arrays in `scr` (2CR + 4R^2 per thread).
extern "C" __global__ void sn_gfactor_g(const void* maps, u32 dbl, u32 mb, const double* psi,
                                        float* g, int* status, u32 nb, u32 c, u32 h, u32 w, u32 r,
                                        u32 sets, dc* scr, u64 t0, u64 tn) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tn) return;
    u64 cr = (u64)c * r, rr = (u64)r * r;
    dc* e = scr + i * (2 * cr + 4 * rr);
    dc* q = e + 2 * cr;
    sn_gf_body(maps, dbl, mb, psi, g, status, c, h, w, r, sets, t0 + i, e, e + cr, q, q + rr,
               q + 2 * rr, q + 3 * rr);
}

// out = x + (lam[s] g[s, p]) root (re, im), the draws at the stream's counters (`add_scaled`).
extern "C" __global__ void sn_noise(const float2* x, float2* out, const float* lam,
                                    const float* g, u64 total, u64 n, u32 hw, float root,
                                    u64 seed, u64 stride, u64 off_re, u64 off_im) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / n, j = i % n;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    float m = __fmul_rn(__fmul_rn(lam[s], g[s * hw + j % hw]), root);
    float re = normal_f32(k0, k1, s * stride + off_re + j);
    float im = normal_f32(k0, k1, s * stride + off_im + j);
    out[i] = add_alpha(x[i], mul_real(make_float2(re, im), m));
}
