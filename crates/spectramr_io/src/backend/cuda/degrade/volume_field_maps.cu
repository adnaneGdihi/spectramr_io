// ---- Field and geometry axes of a volume (volume/field_maps.rs; the host is
// degrade/volume/field_maps). A factor is made once per (sample, voxel) and multiplied into that
// voxel's `c` coils; float operations follow the host's order. `ax` holds the D, H and W axes one
// after the other, `vol` = D H W, `total` = B vol. ----

// The subject, slice, row and column of flat index i over [B, D, H, W]; r = i % vol, vol = D H W.
struct VfAt {
    u64 b, r, vol;
    u32 k, j, x;
};
__device__ __forceinline__ VfAt vf_at(u64 i, u32 d, u32 h, u32 w) {
    u64 hw = (u64)h * w;
    VfAt a;
    a.vol = hw * d;
    a.b = i / a.vol;
    a.r = i % a.vol;
    a.k = (u32)(a.r / hw);
    a.j = (u32)(a.r / w % h);
    a.x = (u32)(a.r % w);
    return a;
}

__device__ __forceinline__ float2 vf_times(float2 z, float g) { return vo_scale(z, g); }
__device__ __forceinline__ float2 vf_times(float2 z, float2 m) { return cmul(z, m); }

// out = x times the voxel's factor g, in each of its c coils.
template <class G>
__device__ __forceinline__ void vf_coils(const float2* x, float2* out, const VfAt& a, u32 c, G g) {
    for (u32 q = 0; q < c; ++q) {
        u64 at = (a.b * c + q) * a.vol + a.r;
        out[at] = vf_times(x[at], g);
    }
}

// The host's `peak`: the bits' maximum at least `fl`, a NaN kept.
__device__ __forceinline__ float vf_top(u32 bits, float fl) {
    float p = __uint_as_float(bits);
    return isnan(p) || p >= fl ? p : fl;
}

// Per sample the largest |v[stride i + slot]|, or for comps = 3 the largest norm of a triple.
extern "C" __global__ void vf_peak(const float* v, u32 stride, u32 slot, u32 comps, u64 vol,
                                   u64 total, u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float* t = v + i * stride + slot;
    float m = t[0];
    if (comps == 3) m = __fsqrt_rn(VA(VA(VM(t[0], t[0]), VM(t[1], t[1])), VM(t[2], t[2])));
    warp_max(peak + i / vol, __float_as_uint(fabsf(m)));
}

__device__ __forceinline__ float vf_pow(float v, u32 e) {
    return e == 0 ? 1.0f : e == 1 ? v : e == 2 ? VM(v, v) : VM(VM(v, v), v);
}

// Poly::row less the sample's mean (`less`, null: none), `comps` values per voxel at `stride`.
// terms: nt packed exponents (a | b << 2 | c << 4), then their nt weights.
extern "C" __global__ void vf_poly(const float* ax, const float* coef, const u32* terms, u32 nt,
                                   u32 comps, const float* less, u32 stride, u32 d, u32 h, u32 w,
                                   u64 total, float* out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt a = vf_at(i, d, h, w);
    float z = ax[a.k], y = ax[d + a.j], x = ax[d + h + a.x];
    for (u32 q = 0; q < comps; ++q) {
        const float* c = coef + (a.b * comps + q) * nt;
        float s = 0.0f;
        for (u32 t = 0; t < nt; ++t) {
            u32 e = terms[t];
            float m = VM(VM(vf_pow(z, e & 3), vf_pow(y, e >> 2 & 3)), vf_pow(x, e >> 4));
            s = VA(s, VM(c[t], VM(__uint_as_float(terms[nt + t]), m)));
        }
        out[i * stride + q] = less ? VS(s, less[a.b]) : s;
    }
}

// Upsampled::row at slot `slot`; a stride of 2 is a complex buffer, its imaginary part zeroed.
// taps: the D entries then the H entries of (i0, i1, l0, l1).
extern "C" __global__ void vf_noise(const float* rows, const uint4* taps, u32 dc, u32 hc,
                                    u32 stride, u32 slot, u32 d, u32 h, u32 w, u64 total,
                                    float* out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt a = vf_at(i, d, h, w);
    uint4 z = taps[a.k], y = taps[d + a.j];
    const float* r = rows + a.b * dc * hc * w + a.x;
    float b0 = __uint_as_float(y.z), b1 = __uint_as_float(y.w);
    float v[2];
    for (int q = 0; q < 2; ++q) {
        u64 at = (u64)(q ? z.y : z.x) * hc;
        v[q] = __fmaf_rn(r[(at + y.x) * w], b0, VM(r[(at + y.y) * w], b1));
    }
    out[i * stride + slot] =
        __fmaf_rn(v[0], __uint_as_float(z.z), VM(v[1], __uint_as_float(z.w)));
    if (stride == 2) out[2 * i + 1] = 0.0f;
}

// b0: the squared forward differences of v.x (zero at the far edges; the slice axis when
// `through`) into v.y.
extern "C" __global__ void vf_grad(float* v, u32 through, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt a = vf_at(i, d, h, w);
    float f = v[2 * i];
    float gy = a.j + 1 < h ? VS(v[2 * (i + w)], f) : 0.0f;
    float gx = a.x + 1 < w ? VS(v[2 * (i + 1)], f) : 0.0f;
    float gz = through && a.k + 1 < d ? VS(v[2 * (i + (u64)h * w)], f) : 0.0f;
    v[2 * i + 1] = VA(VA(VM(gz, gz), VM(gy, gy)), VM(gx, gx));
}

// susceptibility: the dipole kernel in FFT order times `inv` = 1 / N.
extern "C" __global__ void vf_dipole(float2* f, const float* k2, u32 along, float inv, u32 d, u32 h,
                                     u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt a = vf_at(i, d, h, w);
    float q[3] = {k2[a.k], k2[d + a.j], k2[d + h + a.x]};
    float s = VA(VA(q[0], q[1]), q[2]);
    float g = s > 0.0f ? VS((float)(1.0 / 3.0), VD(q[along], fmaxf(s, 1.17549435e-38f))) : 0.0f;
    f[i] = vo_scale(f[i], VM(g, inv));
}

// b0 (dipole 0): phase kp v.x, gain exp(kg v.y / peak). susceptibility: f = v.x / peak, phase
// kp f, gain exp(kg f^2) in [0, 1]. `fl`: the peak's floor. `slice`: times |sinc(dphi / 2 pi)|
// along D.
extern "C" __global__ void vf_phase(const float2* x, float2* out, const float2* v, const u32* peak,
                                    u32 dipole, float fl, float kp, float kg, u32 slice,
                                    float ratio, u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt a = vf_at(i, d, h, w);
    // `per` divides v.x: the peak, or 1 where v.x is the phase itself.
    float top = vf_top(peak[a.b], fl), per = dipole ? top : 1.0f;
    float f = VD(v[i].x, per), g;
    if (dipole) {
        g = exp_f32(VM(kg, VM(f, f)));
        g = g < 0.0f ? 0.0f : g > 1.0f ? 1.0f : g;
    } else {
        g = exp_f32(VM(kg, VD(v[i].y, top)));
    }
    float sn, cs;
    if (slice) {
        u64 hw = (u64)h * w;
        u32 lo = a.k ? a.k - 1 : 0, hi = a.k + 1 < d ? a.k + 1 : d - 1;
        float p1 = VD(v[i + (hi - a.k) * hw].x, per), p0 = VD(v[i - (a.k - lo) * hw].x, per);
        float df = VS(VM(kp, p1), VM(kp, p0));
        if (hi - lo == 2) df = VD(df, 2.0f);
        float t = VD(VM(df, ratio), 6.28318548f);
        if (t != 0.0f) {
            float p = VM(3.14159274f, t);
            rt_sincos(p, &sn, &cs);
            g = VM(g, fabsf(VD(sn, p)));
        }
    }
    rt_sincos(VM(kp, f), &sn, &cs);
    vf_coils(x, out, a, c, make_float2(VM(cs, g), VM(sn, g)));
}

// concomitant_phase: one plane of phases; sq holds y^2 (H) then x^2 (W).
extern "C" __global__ void vf_maxwell(const float2* x, float2* out, const float* sq, float g2,
                                      float two_b0, float gamma, float two_pi, float tau, u32 h,
                                      u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float fc = VD(VM(g2, VA(sq[h + i % w], sq[i / w % h])), two_b0);
    float sn, cs;
    rt_sincos(VM(tau, VD(VM(gamma, fc), two_pi)), &sn, &cs);
    out[i] = cmul(x[i], make_float2(cs, sn));
}

// bias: cs holds the B D, then the B H, then the B W cosines.
extern "C" __global__ void vf_bias(const float2* x, float2* out, const float* cs, float a, u32 b,
                                   u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt p = vf_at(i, d, h, w);
    float z = cs[p.b * d + p.k], y = cs[(u64)b * d + p.b * h + p.j];
    float e = cs[(u64)b * (d + h) + p.b * w + p.x];
    float g = exp_f32(VM(VM(VM(a, e), y), z));
    vf_coils(x, out, p, c, g);
}

// (sin, cos) of a + sgn b.
__device__ __forceinline__ double2 vf_turn(double2 a, double2 b, double sgn) {
    double sb = DM(sgn, b.x);
    return make_double2(DA(DM(a.x, b.y), DM(a.y, sb)), DS(DM(a.y, b.y), DM(a.x, sb)));
}

// coil_miscal: 1 + a mean_m cos(z + y + x), wv the Waves table [B, modes, D + H + W].
extern "C" __global__ void vf_miscal(const float2* x, float2* out, const double2* wv, u32 modes,
                                     float a, u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt p = vf_at(i, d, h, w);
    u64 n = (u64)d + h + w;
    float s = 0.0f;
    for (u32 m = 0; m < modes; ++m) {
        const double2* t = wv + (p.b * modes + m) * n;
        double2 zy = vf_turn(t[p.k], t[d + p.j], 1.0), e = t[d + h + p.x];
        s = VA(s, sm_mode(zy.x, zy.y, e.x, e.y));
    }
    float g = VA(1.0f, VM(a, VD(s, 4.0f)));
    vf_coils(x, out, p, c, g);
}

// geometric_warp's raw (dz, dy, dx), displace.rs::add_wave; an axis of one sample stays 0.
extern "C" __global__ void vf_waves(const double2* wv, u32 modes, u32 d, u32 h, u32 w, u64 total,
                                    float* out) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt p = vf_at(i, d, h, w);
    u64 n = (u64)d + h + w;
    float mz = d > 1, my = h > 1, mx = w > 1, s[3] = {0.0f, 0.0f, 0.0f};
    for (u32 m = 0; m < modes; ++m) {
        const double2* t = wv + (p.b * modes + m) * n;
        double2 z = t[p.k], y = t[d + p.j], e = t[d + h + p.x];
        double2 sum = vf_turn(z, y, 1.0), dif = vf_turn(z, y, -1.0);
        double u = DM(dif.y, e.y), v = DM(dif.x, e.x);
        s[0] = VA(s[0], VM(__double2float_rn(DA(u, v)), mz));
        s[1] = VA(s[1], VM(__double2float_rn(DS(u, v)), my));
        s[2] = VA(s[2], VM(__double2float_rn(DA(DM(sum.x, e.y), DM(sum.y, e.x))), mx));
    }
    for (int q = 0; q < 3; ++q) out[3 * i + q] = s[q];
}

// The raw triple scaled to voxels (displace.rs::scaled), then x pulled back (gs_tri). kind 0:
// readout, p = gains and bandwidth, peak two per sample; 1: waves, p the voxel; 2: p = to_px.
// f0, f1: the floors of the sample's first and second peak.
extern "C" __global__ void vf_warp(const float2* x, float2* out, const float* raw, const u32* peak,
                                   u32 kind, float p0, float p1, float p2, float target,
                                   float f0, float f1, const float* lin, u32 b, u32 c, u32 d,
                                   u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt a = vf_at(i, d, h, w);
    const float* t = raw + 3 * i;
    float px[3];
    if (kind == 0) {
        float u = VM(VD(t[0], vf_top(peak[a.b], f0)), p0);
        float v = VM(VD(t[1], vf_top(peak[b + a.b], f1)), p1);
        px[0] = px[1] = 0.0f;
        px[2] = VD(VA(u, v), p2);
    } else if (kind == 1) {
        float s = VM(VD(1.0f, vf_top(peak[a.b], f0)), target);
        px[0] = VD(VM(t[0], s), p0);
        px[1] = VD(VM(t[1], s), p1);
        px[2] = VD(VM(t[2], s), p2);
    } else {
        px[0] = VM(t[0], p0);
        px[1] = VM(t[1], p1);
        px[2] = VM(t[2], p2);
    }
    u32 n[3] = {d, h, w};
    float g[3] = {lin[a.k], lin[d + a.j], lin[d + h + a.x]};
    for (int q = 0; q < 3; ++q) {
        float steps = (float)(n[q] > 2 ? n[q] - 1 : 1);
        g[q] = VA(g[q], VM(VD(VM(2.0f, px[q]), steps), n[q] > 1 ? 1.0f : 0.0f));
    }
    u64 hw = (u64)h * w;
    for (u32 q = 0; q < c; ++q) {
        u64 base = (a.b * c + q) * a.vol;
        float acc[2];
        gs_tri<2>((const float*)(x + base), 2, 2ull * w, 2 * hw, w, h, d, g[2], g[1], g[0], true,
                  true, acc);
        out[base + a.r] = make_float2(acc[0], acc[1]);
    }
}
