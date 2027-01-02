// ---- Metal, chemical shift, flow and gradient hardware on (B, C, D, H, W) batches
// (volume/chemistry.rs; the host plans are degrade/volume/chemistry). Uses volume.cu's helpers. ----

// x[i] g in x's dtype.
__device__ __forceinline__ void vc_put(const void* x, void* out, u32 real, u64 i, float g) {
    if (real) ((float*)out)[i] = rt_canon(VM(((const float*)x)[i], g));
    else ((float2*)out)[i] = rt_canon(mul_real(((const float2*)x)[i], g));
}

// The splat's bandwidths (Hz), slice thickness and pitch (mm) and corners in use.
struct VcMetal {
    float bw, rf, thk, pitch;
    u32 corners;
};

// Corner q of source (k, j) of a d x w plane (metal.rs::corner_taps): its target and weight.
__device__ __forceinline__ u32 vc_corner(float hz, const VcMetal& m, u32 k, u32 j, u32 d, u32 w,
                                         u32 q, float* wt) {
    float shift = -VD(hz, m.bw);
    float dz = m.corners == 4 ? VD(VD(VM(-m.thk, hz), m.rf), m.pitch) : 0.0f;
    float top = (float)(w - 1), deep = (float)(d - 1);
    float pos = VA((float)j, shift), zpos = VA((float)k, dz);
    float xi = floorf(pos), zi = floorf(zpos), xf = VS(pos, xi), zf = VS(zpos, zi);
    u32 cz = q >> 1, cx = q & 1;
    float ix = VA(xi, (float)cx), iz = VA(zi, (float)cz);
    bool ok = ix >= 0.0f && ix <= top && iz >= 0.0f && iz <= deep;
    *wt = ok ? VM(cz ? zf : VS(1.0f, zf), cx ? xf : VS(1.0f, xf)) : 0.0f;
    return (u32)fminf(fmaxf(iz, 0.0f), deep) * w + (u32)fminf(fmaxf(ix, 0.0f), top);
}

// Per voxel (b, k, j, i), metal.rs Params::dipole with B0 along axis b0 of (z, y, x): the offset (Hz), the kept fraction, and one count per corner in the
// target's cell of its (sample, row) plane of d w cells.
extern "C" __global__ void vc_metal_map(const float* zs, const float* ys, const float* xs,
                                        float a2, float scale, float bw, float te, float rf,
                                        float thk, float pitch, u32 echo, u32 b0, u32 corners,
                                        u32 d, u32 h, u32 w, u64 total, float* off, float* keep,
                                        u32* cells) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VcMetal m = {bw, rf, thk, pitch, corners};
    u64 hw = (u64)h * w, vol = hw * d, b = i / vol, r = i % vol;
    u32 k = (u32)(r / hw), j = (u32)((r / w) % h), xi = (u32)(r % w);
    float z = zs[b * d + k], y = ys[b * h + j], x = xs[b * w + xi];
    float n = b0 == 0 ? z : (b0 == 1 ? y : x);
    float s2 = VA(VA(VM(z, z), VM(y, y)), VM(x, x));
    float r2 = fmaxf(s2, a2), rr = __fsqrt_rn(r2);
    float hz = VD(VM(scale, VS(VD(VM(3.0f, VM(n, n)), r2), 1.0f)), VM(VM(rr, rr), rr));
    float kp = s2 >= a2 ? 1.0f : 0.0f;
    if (echo) {
        float r5 = powf(rr, 5.0f), dw = b0 == 0 ? VD(VM(6.0f, n), r5) : 0.0f;
        float g = VM(scale, VA(VS(dw, VD(VM(VM(15.0f, VM(n, n)), z), powf(rr, 7.0f))),
                               VD(VM(3.0f, z), r5)));
        float p = VM(RT_PI_F, VM(VM(VM(g, thk), te), 1e-3f));
        kp = VM(kp, fabsf(p == 0.0f ? 1.0f : VD(sinf(p), p)));
    }
    off[i] = hz;
    keep[i] = kp;
    u32* cell = cells + (b * h + j) * ((u64)d * w);
    for (u32 q = 0; q < corners; ++q) {
        float wt;
        atomicAdd(cell + vc_corner(hz, m, k, xi, d, w, q, &wt), 1u);
    }
}

// The counts of each plane to the end offsets of its cells' lists.
extern "C" __global__ void vc_metal_ends(u32* cells, u64 planes, u32 dw) {
    u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= planes) return;
    u32* cell = cells + p * dw;
    u32 sum = 0;
    for (u32 t = 0; t < dw; ++t) cell[t] = sum += cell[t];
}

// Every tap, corner dw + source, into its target's list, in any order; an end offset counts down to
// the list's start.
extern "C" __global__ void vc_metal_place(const float* off, float bw, float rf, float thk,
                                          float pitch, u32 corners, u32 d, u32 h, u32 w, u64 total,
                                          u32* cells, u32* list) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VcMetal m = {bw, rf, thk, pitch, corners};
    u64 hw = (u64)h * w, vol = hw * d, b = i / vol, r = i % vol;
    u32 k = (u32)(r / hw), j = (u32)((r / w) % h), xi = (u32)(r % w), dw = d * w;
    u64 plane = (b * h + j) * dw;
    for (u32 q = 0; q < corners; ++q) {
        float wt;
        u32 t = vc_corner(off[i], m, k, xi, d, w, q, &wt);
        list[plane * corners + atomicSub(cells + plane + t, 1u) - 1] = q * dw + k * w + xi;
    }
}

// The taps [lo, hi) of cell t of a plane.
__device__ __forceinline__ void vc_list(const u32* cell, u32 t, u32 dw, u32 corners, u32* lo,
                                        u32* hi) {
    *lo = cell[t];
    *hi = t + 1 < dw ? cell[t + 1] : corners * dw;
}

// Each list ascending (Shell's sort), which is the order of the owner's scatter_add_.
extern "C" __global__ void vc_metal_sort(const u32* cells, u32* list, u32 corners, u32 dw,
                                         u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 plane = i / dw * dw;
    u32 lo, hi;
    vc_list(cells + plane, (u32)(i % dw), dw, corners, &lo, &hi);
    u32* l = list + plane * corners + lo;
    u32 n = hi - lo;
    for (u32 gap = n / 2; gap > 0; gap /= 2)
        for (u32 e = gap; e < n; ++e) {
            u32 v = l[e], at = e;
            for (; at >= gap && l[at - gap] > v; at -= gap) l[at] = l[at - gap];
            l[at] = v;
        }
}

// out[b, c, k, j, i]: the taps of cell (k, i) of plane (b, j) summed in list order.
extern "C" __global__ void vc_metal_gather(const void* x, void* out, u32 real, const float* off,
                                           const float* keep, const u32* cells, const u32* list,
                                           float bw, float rf, float thk, float pitch, u32 corners,
                                           u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VcMetal m = {bw, rf, thk, pitch, corners};
    u64 hw = (u64)h * w, vol = hw * d, cv = i / vol, b = cv / c, r = i % vol;
    u32 k = (u32)(r / hw), j = (u32)((r / w) % h), xi = (u32)(r % w), dw = d * w;
    u64 plane = (b * h + j) * dw;
    u32 lo, hi;
    vc_list(cells + plane, k * w + xi, dw, corners, &lo, &hi);
    const u32* l = list + plane * corners;
    float re = 0.0f, im = 0.0f;
    for (u32 e = lo; e < hi; ++e) {
        u32 q = l[e] / dw, s = l[e] % dw, sk = s / w, sj = s % w;
        u64 v = (sk * (u64)h + j) * w + sj, at = b * vol + v, src = cv * vol + v;
        float wt;
        vc_corner(off[at], m, sk, sj, d, w, q, &wt);
        float2 z = real ? make_float2(VM(((const float*)x)[src], keep[at]), 0.0f)
                        : mul_real(((const float2*)x)[src], keep[at]);
        re = VA(re, VM(z.x, wt));
        im = VA(im, VM(z.y, wt));
    }
    if (real) ((float*)out)[i] = rt_canon(re);
    else ((float2*)out)[i] = rt_canon(make_float2(re, im));
}

// The float bits as an unsigned in the floats' order, and back.
__device__ __forceinline__ u32 vc_key(float v) {
    u32 u = __float_as_uint(v);
    return u >> 31 ? ~u : u | 0x80000000u;
}
__device__ __forceinline__ float vc_unkey(u32 k) {
    return __uint_as_float(k >> 31 ? k & 0x7fffffffu : ~k);
}

// Each sample's largest ~key (its minimum) and key of a finite field of `vol` values.
extern "C" __global__ void vc_range(const float* f, u64 vol, u64 total, u32* range) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 key = vc_key(f[i]), *r = range + 2 * (i / vol);
    warp_max(r, ~key);
    warp_max(r + 1, key);
}

// chemical_shift_phase: x |(1 - f) + f e^{i phi}|; f is the map's sample (i / vol / c) % maps, or
// the seeded field over its peak, rescaled by its range to [0, ff].
extern "C" __global__ void vc_fat(const void* x, void* out, u32 real, const float* f, u32 maps,
                                  const u32* peak, const u32* range, float ff, float cs, float sn,
                                  u32 c, u64 vol, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 b = i / vol / c % maps;
    float v = f[b * vol + i % vol];
    if (peak) {
        float p = fmaxf(__uint_as_float(peak[b]), 1.17549435e-38f);
        float lo = VD(vc_unkey(~range[2 * b]), p), hi = VD(vc_unkey(range[2 * b + 1]), p);
        float span = fmaxf(VS(hi, lo), 1.17549435e-38f);
        v = VD(VM(ff, VS(VD(v, p), lo)), span);
    }
    vc_put(x, out, real, i, hypot_cr(VA(VS(1.0f, v), VM(v, cs)), VM(v, sn)));
}

// x times the vessel weight v (discs, or the map through its strides), or with `voids`
// x (1 - v lost).
extern "C" __global__ void vc_vessel(const void* x, void* out, u32 real, const float* ves,
                                     u32 discs, u64 s0, u64 s1, u64 s2, u64 s3, u64 s4, u32 voids,
                                     float lost, u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, q = i / vol, r = i % vol;
    u64 b = q / c, ci = q % c, k = r / hw, j = (r / w) % h, xi = r % w;
    float v = discs ? ves[(b * h + j) * w + xi] : ves[b * s0 + ci * s1 + k * s2 + j * s3 + xi * s4];
    vc_put(x, out, real, i, voids ? VS(1.0f, VM(v, lost)) : v);
}

// out += x (torch's x + alpha out).
extern "C" __global__ void vc_add(const float2* x, float2* out, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = rt_canon(add_alpha(x[i], out[i]));
}

// b0_drift along readout: k *= g e^{i rate[x] shift[line]}, both tables in FFT order.
extern "C" __global__ void vc_ramp(float2* k, const float* shift, const float* rate, u32 lines,
                                   u32 w, float g, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    k[i] = vo_scale(cmul(k[i], cis_f32(VM(rate[i % w], shift[(i / w) % lines]))), g);
}

// gradwarp_residual: x pulled back by neg (d px), d_a = sum_t cs[a][t] z^a y^b x^c over the
// monomials of order 2 and 3 in product(range(4), repeat=3) order (trilinear, border).
// ax and lin: the z, then y, then x coordinates, normalised and of linspace(-1, 1).
extern "C" __global__ void vc_warp(const float2* x, float2* out, const float* coef, const float* ax,
                                   const float* lin, float pz, float py, float px, float neg, u32 c,
                                   u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, q = i / vol, r = i % vol;
    u32 n[3] = {d, h, w}, at[3] = {(u32)(r / hw), d + (u32)((r / w) % h), d + h + (u32)(r % w)};
    float p[3][4], unit[3] = {pz, py, px}, dis[3] = {0.0f, 0.0f, 0.0f}, g[3];
    for (int a = 0; a < 3; ++a) {
        float v = ax[at[a]];
        p[a][0] = 1.0f;
        p[a][1] = v;
        p[a][2] = VM(v, v);
        p[a][3] = VM(p[a][2], v);
    }
    const float* cf = coef + 48 * (q / c);
    int t = 0;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            for (int e = 0; e < 4; ++e) {
                if (a + b + e < 2 || a + b + e > 3) continue;
                float m = VM(VM(p[0][a], p[1][b]), p[2][e]);
                for (int o = 0; o < 3; ++o) dis[o] = VA(dis[o], VM(cf[16 * o + t], m));
                ++t;
            }
    for (int a = 0; a < 3; ++a) {
        float flow = VM(neg, VM(dis[a], unit[a])), steps = (float)(n[a] > 1 ? n[a] - 1 : 1);
        g[a] = VA(lin[at[a]], VM(VD(VM(2.0f, flow), steps), n[a] > 1 ? 1.0f : 0.0f));
    }
    float acc[2];
    gs_tri<2>((const float*)(x + q * vol), 2, 2ull * w, 2ull * hw, w, h, d, g[2], g[1], g[0], true,
              true, acc);
    out[i] = rt_canon(make_float2(acc[0], acc[1]));
}
