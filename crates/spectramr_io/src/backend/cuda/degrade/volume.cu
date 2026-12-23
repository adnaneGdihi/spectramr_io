// ---- Volume degradations on (B, C, D, H, W) complex batches (volume.rs; the host plans are
// degrade/volume/plan.rs). Every float operation the host rounds is an explicit-rounding
// intrinsic; the centred FFT shifts are folded into indexing (sh / ush above). ----

#define VM __fmul_rn
#define VA __fadd_rn
#define VS __fsub_rn
#define VD __fdiv_rn

__device__ __forceinline__ float2 vo_scale(float2 z, float g) { return make_float2(VM(z.x, g), VM(z.y, g)); }

// profile.rs::slab_coverage: the fraction of voxel k inside the slab moved by s voxels (f32).
__device__ __forceinline__ float vo_cov(float s, u32 k, u32 d) {
    float kf = (float)k;
    float lo = fmaxf(VS(kf, 0.5f), VS(s, 0.5f));
    float hi = fminf(VA(kf, 0.5f), VA(s, VS((float)d, 0.5f)));
    float v = VS(hi, lo);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

// through_plane_pve, multislice: the taps along D, replicate padded, float64 sums rounded once.
extern "C" __global__ void vo_taps(const float2* x, float2* out, const float* taps, u32 nt, u32 d,
                                   u64 plane, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 q = i / ((u64)d * plane), p = i % plane;
    long long k = (long long)((i / plane) % d), left = (nt - 1) / 2;
    double re = 0.0, im = 0.0;
    for (u32 t = 0; t < nt; ++t) {
        long long s = k + t - left;
        s = s < 0 ? 0 : (s > (long long)d - 1 ? (long long)d - 1 : s);
        float2 z = x[(q * d + (u64)s) * plane + p];
        re = DA(re, DM((double)taps[t], (double)z.x));
        im = DA(im, DM((double)taps[t], (double)z.y));
    }
    out[i] = make_float2(__double2float_rn(re), __double2float_rn(im));
}

// slice_crosstalk: x times the gain of its slice.
extern "C" __global__ void vo_gain(const float2* x, float2* out, const float* g, u32 d, u64 plane,
                                   u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = vo_scale(x[i], g[(i / plane) % d]);
}

// off_resonance_slice_shift's seeded field (fields.rs::smooth_from) per (b, k, j, i): four cosines
// (rt_sincos, bitwise with the host's sincos_f32) and the per-sample peak |field| as float bits.
extern "C" __global__ void vo_smooth(const float* modes, const float* az, const float* ay,
                                     const float* ax, u32 d, u32 h, u32 w, u64 total, float* field,
                                     u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, r = i % vol;
    u32 b = (u32)(i / vol), k = (u32)(r / hw), j = (u32)((r / w) % h), x = (u32)(r % w);
    const float* m = modes + 16 * (u64)b;
    float s = 0.0f;
    for (int q = 0; q < 4; ++q) {
        float f0 = VM(VS(VM(2.0f, m[4 * q]), 1.0f), 1.5f);
        float f1 = VM(VS(VM(2.0f, m[4 * q + 1]), 1.0f), 1.5f);
        float f2 = VM(VS(VM(2.0f, m[4 * q + 2]), 1.0f), 1.5f);
        float ph = VM(6.28318548f, m[4 * q + 3]);
        float arg = VM(3.14159274f, VA(VA(VM(f0, az[k]), VM(f1, ay[j])), VM(f2, ax[x])));
        float sn, cs;
        rt_sincos(VA(arg, ph), &sn, &cs);
        s = VA(s, cs);
    }
    field[i] = s;
    float a = fabsf(s);
    if (!isnan(a)) atomicMax(peak + b, __float_as_uint(a));
}

// The shift of each voxel, -((-ratio f) / bw), f the field (Hz), or kk f / peak for the seeded
// field (peak != 0); 3-D scales x by the slab coverage, multislice samples x at z + 2 shift /
// steps moves (warp.rs::warp_dz: trilinear, border, align_corners).
extern "C" __global__ void vo_shift(const float2* x, float2* out, const float* field,
                                    const u32* peak, float kk, float ratio, float bw, u32 volume,
                                    const float* lz, const float* ly, const float* lx, float steps,
                                    float moves, u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, q = i / vol, r = i % vol;
    u32 b = (u32)(q / c), k = (u32)(r / hw), j = (u32)((r / w) % h), xi = (u32)(r % w);
    float f = field[(u64)b * vol + r];
    if (peak) {
        float p = __uint_as_float(peak[b]);
        f = VM(kk, VD(f, p > 1.17549435e-38f ? p : 1.17549435e-38f));
    }
    float sh = -VD(VM(-ratio, f), bw);
    if (volume) {
        out[i] = vo_scale(x[i], vo_cov(sh, k, d));
        return;
    }
    float acc[2];
    float gz = VA(lz[k], VM(VD(VM(2.0f, sh), steps), moves));
    gs_tri<2>((const float*)(x + q * vol), 2, 2ull * w, 2ull * hw, w, h, d, lx[xi], ly[j], gz, true,
              true, acc);
    out[i] = make_float2(acc[0], acc[1]);
}

// spin_history, multislice: shot p's state of slice k, the two source slices of the hop dz[b, p]
// weighted by the gains `tab` (null: ones) and the fraction, stored ifftshifted over (H, W).
extern "C" __global__ void vo_hist_ms(const float2* x, float2* tmp, const float* dz,
                                      const float* tab, u32 p, u32 n_shots, int max_hop, u32 c,
                                      u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 plane = (u64)h * w, q = i / ((u64)d * plane), r = i % plane;
    u32 b = (u32)(q / c), k = (u32)((i / plane) % d), j = (u32)(r / w), xi = (u32)(r % w);
    float z = dz[(u64)b * n_shots + p], m0f = floorf(z), f = VS(z, m0f);
    long long m0 = (long long)m0f, oa = -m0, ob = -m0 - 1, top = (long long)d - 1;
    float ga = tab ? tab[(u64)(oa + max_hop) * d + k] : 1.0f;
    float gb = tab ? tab[(u64)(ob + max_hop) * d + k] : 1.0f;
    long long sa = (long long)k + oa, sb = (long long)k + ob;
    sa = sa < 0 ? 0 : (sa > top ? top : sa);
    sb = sb < 0 ? 0 : (sb > top ? top : sb);
    float2 za = x[(q * d + (u64)sa) * plane + r], zb = x[(q * d + (u64)sb) * plane + r];
    float omf = VS(1.0f, f);
    float2 v = make_float2(VA(VM(VM(za.x, ga), omf), VM(VM(zb.x, gb), f)),
                           VA(VM(VM(za.y, ga), omf), VM(VM(zb.y, gb), f)));
    tmp[(q * d + k) * plane + (u64)sh(j, h) * w + sh(xi, w)] = v;
}

// spin_history, 3-D: shot p's state, the volume moved by -dz[b, p] along D, times
// ex (1 - coverage) when `inflow`, stored ifftshifted over (D, H, W).
extern "C" __global__ void vo_hist_vol(const float2* x, float2* tmp, const float* dz, u32 p,
                                       u32 n_shots, u32 inflow, float ex, const float* lz,
                                       const float* ly, const float* lx, float steps, float moves,
                                       u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, q = i / vol, r = i % vol;
    u32 b = (u32)(q / c), k = (u32)(r / hw), j = (u32)((r / w) % h), xi = (u32)(r % w);
    float dzb = dz[(u64)b * n_shots + p];
    float gz = VA(lz[k], VM(VD(VM(2.0f, -dzb), steps), moves));
    float acc[2];
    gs_tri<2>((const float*)(x + q * vol), 2, 2ull * w, 2ull * hw, w, h, d, lx[xi], ly[j], gz, true,
              true, acc);
    float2 v = make_float2(acc[0], acc[1]);
    if (inflow) v = vo_scale(v, VM(ex, VS(1.0f, vo_cov(dzb, k, d))));
    tmp[(q * d + sh(k, d)) * hw + (u64)sh(j, h) * w + sh(xi, w)] = v;
}

// The lines of shot p from the uncentred k-space `tmp` into `acc` (line (kd, kh) centred; D is
// shifted only for 3-D): pass 0 copies, pass 1 adds q^n times the value.
extern "C" __global__ void vo_hist_pick(const float2* tmp, float2* acc, const u32* shots,
                                        const float* qn, u32 p, u32 pass, u32 shift_d, u32 d,
                                        u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 md = (u32)((i / ((u64)h * w)) % d), mh = (u32)((i / w) % h);
    u32 line = (shift_d ? ush(md, d) : md) * h + ush(mh, h);
    if (shots[line] != p) return;
    float2 t = tmp[i];
    if (pass == 0) {
        acc[i] = t;
    } else {
        float g = qn[line];
        float2 a = acc[i];
        acc[i] = make_float2(VA(a.x, VM(t.x, g)), VA(a.y, VM(t.y, g)));
    }
}

// The centred inverse's output: out[k, j, x] = tmp[sh(k), sh(j), sh(x)] s (k unshifted for
// multislice), s = 1 / N over the transformed axes.
extern "C" __global__ void vo_unshift(const float2* tmp, float2* out, float s, u32 shift_d, u32 d,
                                      u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, q = i / (hw * d), r = i % (hw * d);
    u32 k = (u32)(r / hw), j = (u32)((r / w) % h), xi = (u32)(r % w);
    u32 kd = shift_d ? sh(k, d) : k;
    out[i] = vo_scale(tmp[(q * d + kd) * hw + (u64)sh(j, h) * w + sh(xi, w)], s);
}

// inflow_enhancement: x (1 + v (gain[k] - 1)), v the sample's disc weight or the map read through
// its broadcast strides.
extern "C" __global__ void vo_inflow(const float2* x, float2* out, const float* gain,
                                     const float* ves, u32 discs, u64 s0, u64 s1, u64 s2, u64 s3,
                                     u64 s4, u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, q = i / vol, r = i % vol;
    u64 b = q / c, ci = q % c, k = r / hw, j = (r / w) % h, xi = r % w;
    float v = discs ? ves[(b * h + j) * w + xi] : ves[b * s0 + ci * s1 + k * s2 + j * s3 + xi * s4];
    out[i] = vo_scale(x[i], VA(1.0f, VM(v, VS(gain[k], 1.0f))));
}

// ---- The noise family (volume/noise.rs). ----

// dst[k][j][i] = src[(k + sd) % d][(j + sh) % h][(i + sw) % w] * g in every (b, c) volume: the
// shifts of the centred FFT.
extern "C" __global__ void vo_roll(const float2* src, float2* dst, u32 sd, u32 sh, u32 sw, u32 d,
                                   u32 h, u32 w, float g, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, r = i % vol;
    u32 k = (u32)(r / hw), j = (u32)((r / w) % h), x = (u32)(r % w);
    dst[i] = vo_scale(src[(i - r) + (u64)((k + sd) % d) * hw + (u64)((j + sh) % h) * w + (x + sw) % w], g);
}

// emi on the centred k-space: k += g[s] sum_t wt[(plane lines + ky) J + t] tone[t][kx].
extern "C" __global__ void vo_tones(float2* k, const float2* wt, const float2* tone, const float* g,
                                    u32 c, u32 lines, u32 w, u32 j, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 row = i / w, plane = row / lines;
    u32 kx = (u32)(i % w);
    const float2* wp = wt + row * j;
    float2 f = make_float2(0.0f, 0.0f);
    for (u32 t = 0; t < j; ++t) {
        float2 m = cmul(wp[t], tone[(u64)t * w + kx]);
        f = make_float2(VA(f.x, m.x), VA(f.y, m.y));
    }
    k[i] = add_alpha(k[i], mul_real(f, g[plane / c]));
}

// resolution_snr: the host's window over the encoded samples.
extern "C" __global__ void vo_window(float2* k, const float* m, u64 len, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) k[i] = mul_real(k[i], m[i % len]);
}

// spike on the centred 3-D k-space: ka_spike_add's values without its index shifts.
extern "C" __global__ void vo_spike(float2* k, const float* scale, u32 c, u64 n, u64 per, u64 off,
                                    float p, u64 seed, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 plane = i / n, s = plane / c, coil = plane % c, q = i % n;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    u64 base = s * per + off;
    if (!(uniform_f32(k0, k1, base + q) < p)) return;
    float u1 = uniform_f32(k0, k1, base + n + coil * n + q);
    if (u1 < 1e-12f) u1 = 1e-12f;
    float t = VM(uniform_f32(k0, k1, base + n + (c + coil) * n + q), 6.28318530717958647692f);
    float2 v = mul_real(cis_f32(t), __fsqrt_rn(VM(-2.0f, logf(u1))));
    const float root2 = 1.41421356237309504880f;
    v = make_float2(VD(v.x, root2), VD(v.y, root2));
    k[i] = add_alpha(k[i], mul_real(v, scale[s]));
}

// ---- The 3-D k-space mask and window axes (volume/kspace.rs). ----

// k *= m[(s % samples) lines + line][i % width], s the sample of the (b, c) volume.
extern "C" __global__ void vo_kmul(float2* k, const float* m, u32 c, u32 samples, u32 lines, u32 w,
                                   u32 width, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 row = i / w, s = (row / lines / c) % samples;
    u64 at = (s * lines + row % lines) * width + (width == 1 ? 0 : i % w);
    k[i] = mul_real(k[i], m[at]);
}

// k *= m[s lines + line], constant along the readout.
extern "C" __global__ void vo_kphase(float2* k, const float2* m, u32 c, u32 lines, u32 w,
                                     u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 row = i / w;
    k[i] = cmul(k[i], m[(row / lines / c) * lines + row % lines]);
}

// k *= 1 where sample s's uniform at (kz, ky, kx) is below thr, else 0; coils share the draw.
extern "C" __global__ void vo_kkeep(float2* k, const float* thr, u32 nb, u32 c, u64 per, u64 stride,
                                    u64 off, u64 seed, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / per / c, q = i % per;
    float u1 = uniform_f32((u32)seed, (u32)(seed >> 32), s * stride + off + q);
    k[i] = mul_real(k[i], u1 < thr[q] ? 1.0f : 0.0f);
}

// x + iq conj(x(-r)) about the centre voxel of (D, H, W).
extern "C" __global__ void vo_mirror(const float2* x, float2* out, u32 d, u32 h, u32 w, float iq,
                                     u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, r = i % vol;
    u32 k = (u32)(r / hw), j = (u32)((r / w) % h), xi = (u32)(r % w);
    u32 mk = (d + (1 - d % 2) - 1 - k) % d, mj = (h + (1 - h % 2) - 1 - j) % h;
    u32 mx = (w + (1 - w % 2) - 1 - xi) % w;
    float2 m = x[(i - r) + (u64)mk * hw + (u64)mj * w + mx];
    out[i] = add_alpha(x[i], mul_real(make_float2(m.x, -m.y), iq));
}

// The centre voxel of every coil plus (dc peak[s], 0) through add_alpha.
extern "C" __global__ void vo_centre(float2* out, const float* peak, u32 n, u32 c, u64 per,
                                     u64 centre, float dc) {
    u32 p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    u64 at = (u64)p * per + centre;
    out[at] = add_alpha(out[at], make_float2(__fmul_rn(dc, peak[p / c]), 0.0f));
}
