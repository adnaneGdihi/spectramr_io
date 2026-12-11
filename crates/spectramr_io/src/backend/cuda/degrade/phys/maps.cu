// ---- coil_miscal, chemical_shift_phase, b1_transmit, dielectric_b1 (phys/maps.rs) ----

// coil_miscal's angle terms in ph_sm_tab's layout: column (sin, cos)(fx x), row (sin, cos)(fy y
// + ph), fx = 3 pi u[k], fy = 3 pi u[4 + k], ph = 2 pi u[8 + k] (fields.rs, float32 products).
extern "C" __global__ void ph_miscal_tab(const float* uni, u32 b, u32 h, u32 w, const float* ys,
                                         const float* xs, double2* tab) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per = (u64)(h + w) * 4;
    if (i >= per * b) return;
    u32 s = (u32)(i / per), r = (u32)(i % per), m = r % 4, p = r / 4;
    const float* q = uni + (u64)s * 12;
    const float pi = 3.14159265358979323846f;
    double sn, cs;
    if (p < w) {
        float fx = FM(FM(q[m], 3.0f), pi);
        fd_sincos(DM((double)fx, (double)xs[p]), &sn, &cs);
    } else {
        float fy = FM(FM(q[4 + m], 3.0f), pi);
        float ph = FM(q[8 + m], (float)6.283185307179586);
        fd_sincos(DA(DM((double)fy, (double)ys[p - w]), (double)ph), &sn, &cs);
    }
    tab[i] = make_double2(sn, cs);
}

// f = a + c (f pre), in place (miscal: 1 + amp (sum / 4); b1: 1 + kappa_peak f).
extern "C" __global__ void ph_affine(float* f, u64 n, float pre, float a, float c) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) f[i] = FA(a, FM(c, FM(f[i], pre)));
}

// chemical_shift_phase's gain |(1 - f) + f e^{i phi}| of the fat fraction f: the map itself
// (`mm` null) or the smooth field rescaled to [0, ff] by its per-sample extrema.
extern "C" __global__ void ph_csp_gain(const float* f, const u32* mm, const u32* nan, u32 b,
                                       u64 hw, float ff, float cs, float sn, float* gain) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * b) return;
    float v = f[i];
    if (mm) {
        u64 s = i / hw;
        float lo, span;
        if (nan[s]) {
            lo = __int_as_float(0x7fc00000);
            span = lo;
        } else {
            lo = funkey(mm[2 * s]);
            span = fmaxf(FS(funkey(mm[2 * s + 1]), lo), 1.17549435e-38f);
        }
        v = FD(FM(ff, FS(v, lo)), span);
    }
    gain[i] = hypot_cr(FA(FS(1.0f, v), FM(v, cs)), FM(v, sn));
}

// b1_transmit's shape 0.7 (2 e^{-(x^2 + y^2) / 0.5} - 1) + 0.3 f on field_coords, in place over
// the unit-peak smooth field, and its |peak| bits.
extern "C" __global__ void ph_b1_shape(float* f, u32 b, u32 h, u32 w, const float* ys,
                                       const float* xs, float wr, u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= hw * b) return;
    u32 p = (u32)(i % hw);
    float x = xs[p % w], y = ys[p / w];
    float r2 = FA(FA(FM(x, x), FM(y, y)), 0.0f);
    float c = FS(FM(2.0f, expf(FD(-r2, 0.5f))), 1.0f);
    float v = FA(FM(0.7f, c), FM(wr, f[i]));
    f[i] = v;
    atomicMax(peak + i / hw, __float_as_uint(fabsf(v)));
}

// dielectric_b1's full map 1 + amp cos(2 pi |r| / lambda), r in mm, one shared plane.
extern "C" __global__ void ph_dielectric(float* f, u32 h, u32 w, const float* ys,
                                         const float* xs, float amp, float lambda) {
    u32 p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= h * w) return;
    float x = xs[p % w], y = ys[p / w];
    float r = __fsqrt_rn(FA(FA(FM(x, x), FM(y, y)), 0.0f));
    f[p] = FA(1.0f, FM(amp, cosf(FD(FM((float)6.283185307179586, r), lambda))));
}
