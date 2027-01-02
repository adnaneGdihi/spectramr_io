// The transmit, contrast and parallel-imaging volume axes (volume/contrast.rs) on
// (B, C, D, H, W) batches: the maps that depend on (z, y, x) and the SENSE solves over the aliased
// rows of the (D, H) plane. What is per voxel or per sample runs the slice kernels of
// degrade_phys.cu and sense.cu with D H W voxels a plane. Every float operation the host rounds is
// an explicit-rounding intrinsic.

#define XM __fmul_rn
#define XA __fadd_rn
#define XS __fsub_rn
#define XD __fdiv_rn
#define VC_MAXC 32
#define VC_MAXR 8
// rows[]: the clamped row of a member, this bit set when the member is past the plane.
#define VC_PAST 0x80000000u

// b1_transmit's shape 0.7 (2 e^{-(x^2 + y^2 + z^2) / 0.5} - 1) + 0.3 f (transmit.rs::bright_kappa),
// in place over the unit-peak smooth field, and its |peak| bits.
extern "C" __global__ void vc_b1_shape(float* f, u32 b, u32 d, u32 h, u32 w, const float* zs,
                                       const float* ys, const float* xs, float wr, u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w, vol = hw * d;
    if (i >= vol * b) return;
    u64 p = i % vol;
    float z = zs[p / hw], y = ys[p / w % h], x = xs[p % w];
    float r2 = XA(XA(XM(x, x), XM(y, y)), XM(z, z));
    float c = XS(XM(2.0f, exp_f32(XD(-r2, 0.5f))), 1.0f);
    float v = XA(XM(0.7f, c), XM(wr, f[i]));
    f[i] = v;
    atomicMax(peak + i / vol, __float_as_uint(fabsf(v)));
}

// dielectric_b1's full map 1 + amp cos(2 pi |r| / lambda), r in mm, one volume for the batch.
extern "C" __global__ void vc_dielectric(float* f, u32 d, u32 h, u32 w, const float* zs,
                                         const float* ys, const float* xs, float amp,
                                         float lambda) {
    u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (p >= hw * d) return;
    float z = zs[p / hw], y = ys[p / w % h], x = xs[p % w];
    float r = __fsqrt_rn(XA(XA(XM(x, x), XM(y, y)), XM(z, z)));
    f[p] = XA(1.0f, XM(amp, cosf(XD(XM(6.28318530717958647693f, r), lambda))));
}

// The seeded coil maps before their normalisation (maps_seeded.rs): coil q of the batch from its
// lobe (centre, width, tilt, phi0).
extern "C" __global__ void vc_maps(const float* lobe, const float* zs, const float* ys,
                                   const float* xs, float2* maps, u64 total, u32 d, u32 h, u32 w) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, p = i % vol;
    const float* l = lobe + 8 * (i / vol);
    float z = zs[p / hw], y = ys[p / w % h], x = xs[p % w];
    float w2 = XM(2.0f, XM(l[3], l[3]));
    float dz = XS(z, l[0]), dy = XS(y, l[1]), dx = XS(x, l[2]);
    float r2 = XA(XA(XM(dz, dz), XM(dy, dy)), XM(dx, dx));
    float amp = exp_f32(XD(-r2, w2));
    float s = XA(XA(XM(l[4], z), XM(l[5], y)), XM(l[6], x));
    float sn, cs;
    rt_sincos(XA(XM(RT_PI_F, s), l[7]), &sn, &cs);
    maps[i] = make_float2(XM(amp, cs), XM(amp, sn));
}

// The maps and sets of one call. `n` = D H W voxels; `rows` holds `r` member rows a set. The
// kernels take the fields as their first parameters (SETS_ARGS).
struct Sets {
    const void* maps;
    u32 dbl, mb;
    const double* psi;
    const u32* rows;
    int* status;
    u64 n;
    u32 c, w, r, sets;
};
#define SETS_ARGS \
    const void *maps, u32 dbl, u32 mb, const double *psi, const u32 *rows, int *status, u64 n, \
        u32 c, u32 w, u32 r, u32 sets
#define SETS_HERE {maps, dbl, mb, psi, rows, status, n, c, w, r, sets}

// Coil k of map sample `sm` at voxel `p` (float32 seeded maps, or float64 given).
__device__ __forceinline__ dc vc_map(const Sets& q, u64 s, u32 k, u64 p) {
    u64 at = ((q.mb ? s : 0) * q.c + k) * q.n + p;
    if (q.dbl) return dc_mk(((const double*)q.maps)[2 * at], ((const double*)q.maps)[2 * at + 1]);
    float2 v = ((const float2*)q.maps)[at];
    return dc_mk((double)v.x, (double)v.y);
}

// g of set t (sample, set, column): sqrt(max(0, Re [A_l^-1]_jj Re A_jj)) (coils/sense.rs).
__device__ void vc_gf_body(const Sets& q, float* g, u64 t, dc* e, dc* tt, dc* a, dc* ld, dc* wk,
                           dc* ai) {
    u64 x = t % q.w, set = t / q.w % q.sets, s = t / ((u64)q.sets * q.w);
    const u32* rows = q.rows + set * q.r;
    u32 r = q.r;
    for (u32 k = 0; k < q.c; ++k)
        for (u32 j = 0; j < r; ++j)
            e[k * r + j] = vc_map(q, s, k, (u64)(rows[j] & ~VC_PAST) * q.w + x);
    if (sn_normal(e, q.psi, q.c, r, tt, a, wk, ld, ai)) q.status[s] = 1;
    for (u32 j = 0; j < r; ++j) {
        if (rows[j] & VC_PAST) continue;
        double g2 = __dmul_rn(ai[j * r + j].re, a[j * r + j].re);
        g[s * q.n + (u64)rows[j] * q.w + x] = __double2float_rn(__dsqrt_rn(g2 < 0.0 ? 0.0 : g2));
    }
}

extern "C" __global__ void vc_gfactor(SETS_ARGS, float* g, u64 total) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    Sets q = SETS_HERE;
    dc e[VC_MAXC * VC_MAXR], tt[VC_MAXC * VC_MAXR], a[VC_MAXR * VC_MAXR], ld[VC_MAXR * VC_MAXR],
        wk[VC_MAXR * VC_MAXR], ai[VC_MAXR * VC_MAXR];
    vc_gf_body(q, g, t, e, tt, a, ld, wk, ai);
}

// Any C and R: sets t0 .. t0 + tn, each thread's arrays in `scr` (2CR + 4R^2).
extern "C" __global__ void vc_gfactor_g(SETS_ARGS, float* g, u64 total, dc* scr, u64 t0, u64 tn) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tn) return;
    Sets q = SETS_HERE;
    u64 cr = (u64)c * r, rr = (u64)r * r;
    dc* e = scr + i * (2 * cr + 4 * rr);
    dc* m = e + 2 * cr;
    vc_gf_body(q, g, t0 + i, e, e + cr, m, m + rr, m + 2 * rr, m + 3 * rr);
}

// dm = m' - m at every member of set t: m unfolds the aliased coil values with E = S, m' with
// E' = S (1 + amp eps), eps the unit-peak field of each coil.
__device__ void vc_unfold_body(const Sets& q, const float* eps, const float2* x, float2* dm,
                               float amp, u64 t, dc* e, dc* ep, dc* tt, dc* y, dc* u, dc* a, dc* ld,
                               dc* wk, dc* ai, dc* rhs, dc* m, dc* mp) {
    u64 xi = t % q.w, set = t / q.w % q.sets, s = t / ((u64)q.sets * q.w);
    const u32* rows = q.rows + set * q.r;
    u32 r = q.r, c = q.c;
    for (u32 k = 0; k < c; ++k) {
        u64 vol = (s * c + k) * q.n;
        float2 sum = make_float2(0.0f, 0.0f);
        for (u32 j = 0; j < r; ++j) {
            u64 p = (u64)(rows[j] & ~VC_PAST) * q.w + xi;
            dc v = vc_map(q, s, k, p);
            double gain = (double)XA(1.0f, XM(amp, eps[vol + p]));
            e[k * r + j] = v;
            ep[k * r + j] = dc_mk(__dmul_rn(v.re, gain), __dmul_rn(v.im, gain));
            float2 z = rows[j] & VC_PAST ? make_float2(0.0f, 0.0f) : x[vol + p];
            sum = make_float2(XA(sum.x, z.x), XA(sum.y, z.y));
        }
        y[k] = dc_mk((double)sum.x, (double)sum.y);
    }
    sn_weigh(q.psi, y, c, 1, u);
    int bad = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const dc* ee = pass ? ep : e;
        dc* out = pass ? mp : m;
        bad |= sn_normal(ee, q.psi, c, r, tt, a, wk, ld, ai);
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
    if (bad) q.status[s] = 1;
    for (u32 j = 0; j < r; ++j) {
        if (rows[j] & VC_PAST) continue;
        dc d = dc_sub(mp[j], m[j]);
        dm[s * q.n + (u64)rows[j] * q.w + xi] =
            make_float2(__double2float_rn(d.re), __double2float_rn(d.im));
    }
}

extern "C" __global__ void vc_unfold(SETS_ARGS, const float* eps, const float2* x, float2* dm,
                                     float amp, u64 total) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    Sets q = SETS_HERE;
    dc e[VC_MAXC * VC_MAXR], ep[VC_MAXC * VC_MAXR], tt[VC_MAXC * VC_MAXR], y[VC_MAXC], u[VC_MAXC];
    dc a[VC_MAXR * VC_MAXR], ld[VC_MAXR * VC_MAXR], wk[VC_MAXR * VC_MAXR], ai[VC_MAXR * VC_MAXR];
    dc rhs[VC_MAXR], m[VC_MAXR], mp[VC_MAXR];
    vc_unfold_body(q, eps, x, dm, amp, t, e, ep, tt, y, u, a, ld, wk, ai, rhs, m, mp);
}

// Any C and R: sets t0 .. t0 + tn, each thread's arrays in `scr` (3CR + 2C + 4R^2 + 3R).
extern "C" __global__ void vc_unfold_g(SETS_ARGS, const float* eps, const float2* x, float2* dm,
                                       float amp, u64 total, dc* scr, u64 t0, u64 tn) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tn) return;
    Sets q = SETS_HERE;
    u64 cr = (u64)c * r, rr = (u64)r * r;
    dc* e = scr + i * (3 * cr + 2 * (u64)c + 4 * rr + 3 * (u64)r);
    dc* y = e + 3 * cr;
    dc* m = y + 2 * (u64)c;
    dc* v = m + 4 * rr;
    vc_unfold_body(q, eps, x, dm, amp, t0 + i, e, e + cr, e + 2 * cr, y, y + c, m, m + rr,
                   m + 2 * rr, m + 3 * rr, v, v + r, v + 2 * (u64)r);
}
