// k-space artefacts on device batches (cuda/kart.rs): the receive chain (adc_clipping,
// adc_quantization), RF interference (spike, emi, rf_zipper), the I/Q mirror ghost, coil dropout,
// and the k-space noise of antialias_rolloff / resolution_snr. `o` is the centred FFT's
// orthonormal scale, so `z o` is the host's fft2c output; statistics are fixed-order partials.

// y = fft(x) unnormalised in FFT order; the host's fft2c(x) at FFT index r = (iy, ix) is
// y[r] o e^{-2 pi i (iy cy / h + ix cx / w)} (cy = ceil(h / 2)): the centring shifts as a phase,
// which cancels around a multiply but not around an add or a per-part map. Even sizes take the
// exact sign (a sign flip, never a complex multiply, so no 0 * inf NaN is introduced).
__device__ __forceinline__ float2 ka_true(float2 y, u32 r, u32 h, u32 w, float o, bool back) {
    u32 iy = r / w, ix = r % w;
    y = scale2(y, o);
    if (!(h & 1) && !(w & 1)) return ((iy + ix) & 1) ? make_float2(-y.x, -y.y) : y;
    float2 e = out_shift(iy, ix, h, w);
    return cmul(y, back ? e : make_float2(e.x, -e.y));
}

// NaN-dominant max (`min_max_by_threads`: a NaN key wins).
__device__ __forceinline__ float ka_max(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return b > a ? b : a;
}

// The peak key of z: mode 0 `subject_peak`'s max(|re|, |im|) (NaN when a part is), 1 |z|.
__device__ __forceinline__ float ka_key(float2 z, u32 mode) {
    if (mode == 1) return hypot_cr(z.x, z.y);
    float a = fabsf(z.x), b = fabsf(z.y);
    return (isnan(b) || b > a) ? b : a;
}

// Partial peaks per sample: grid (RBLK, B), as st_sumsq; `kspace`: y is the unnormalised FFT
// (keys of the host's k-space), else the image itself.
extern "C" __global__ void ka_peak(const float2* y, float* part, u64 per, u32 h, u32 w, float o,
                                   u32 mode, u32 kspace) {
    __shared__ float acc[256];
    u32 blk = blockIdx.x, smp = blockIdx.y;
    const float2* p = y + (u64)smp * per;
    float a = -__int_as_float(0x7f800000);
    for (u64 i = (u64)blk * blockDim.x + threadIdx.x; i < per; i += (u64)RBLK * blockDim.x)
        a = ka_max(a, ka_key(kspace ? ka_true(p[i], (u32)(i % ((u64)h * w)), h, w, o, false)
                                     : p[i], mode));
    acc[threadIdx.x] = a;
    __syncthreads();
    for (u32 k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) acc[threadIdx.x] = ka_max(acc[threadIdx.x], acc[threadIdx.x + k]);
        __syncthreads();
    }
    if (threadIdx.x == 0) part[(u64)smp * RBLK + blk] = acc[0];
}

// v[s] = f (floor_at(peak, lo)) (mode 0: f peak, 1: peak / f); `lo` 0 disables the floor.
extern "C" __global__ void ka_peak_fin(const float* part, float* v, u32 nb, float lo, float f,
                                       u32 div) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nb) return;
    float p = -__int_as_float(0x7f800000);
    for (u32 k = 0; k < RBLK; ++k) p = ka_max(p, part[(u64)s * RBLK + k]);
    if (p < lo) p = lo;
    v[s] = div ? __fdiv_rn(p, f) : __fmul_rn(f, p);
}

// Re and Im of the k-space z o: mode 0 torch's clamp to ±l, 1 round_half_even(v / d) d; the
// result times o again (the inverse's scale) in place.
extern "C" __global__ void ka_parts(float2* y, const float* v, u32 h, u32 w, u64 total, u64 per,
                                    float o, u32 mode) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float l = v[i / per];
    u32 rr = (u32)(i % ((u64)h * w));
    float2 z = ka_true(y[i], rr, h, w, o, false);
    float r[2] = {z.x, z.y};
    for (int k = 0; k < 2; ++k) {
        float a = r[k];
        if (mode == 0) {
            float lo = (isnan(a) || isnan(-l)) ? F32_NAN : fmaxf(a, -l);
            r[k] = (isnan(lo) || isnan(l)) ? F32_NAN : fminf(lo, l);
        } else {
            r[k] = __fmul_rn(rintf(__fdiv_rn(a, l)), l);
        }
    }
    y[i] = ka_true(make_float2(r[0], r[1]), rr, h, w, o, true);
}

// D15: per sample, hit[s] |= any (y, x) whose uniform (counter s per + off + i) is below p.
extern "C" __global__ void ka_spike_hits(u32* hit, u32 nb, u64 n, u64 per, u64 off, float p,
                                         u64 seed) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)nb * n) return;
    u64 s = i / n, q = i % n;
    if (uniform_f32((u32)seed, (u32)(seed >> 32), s * per + off + q) < p) atomicOr(hit + s, 1u);
}

// D15 on the unnormalised FFT y in place: each hit position of each coil gains
// sqrt(-2 ln u1) exp(2 pi i u2) / sqrt 2 times scale[s]; every value leaves times o o.
extern "C" __global__ void ka_spike_add(float2* y, const float* scale, u32 c, u32 h, u32 w,
                                        u64 total, u64 per, u64 off, float p, u64 seed,
                                        float o) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, plane = i / hw, s = plane / c, coil = plane % c;
    u32 r = (u32)(i % hw);
    u64 q = (u64)ush(r / w, h) * w + ush(r % w, w);
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    float2 z = ka_true(y[i], r, h, w, o, false);
    u64 base = s * per + off;
    if (uniform_f32(k0, k1, base + q) < p) {
        float u1 = uniform_f32(k0, k1, base + hw + coil * hw + q);
        if (u1 < 1e-12f) u1 = 1e-12f;
        float t = __fmul_rn(uniform_f32(k0, k1, base + hw + (c + coil) * hw + q),
                            6.28318530717958647692f);
        float2 v = mul_real(cis_f32(t), __fsqrt_rn(__fmul_rn(-2.0f, logf(u1))));
        const float root2 = 1.41421356237309504880f;
        v = make_float2(__fdiv_rn(v.x, root2), __fdiv_rn(v.y, root2));
        z = add_alpha(z, mul_real(v, scale[s]));
    }
    y[i] = ka_true(z, r, h, w, o, true);
}

// out[i] = x[i] where no sample of the call was hit (the host returns the complexified x).
extern "C" __global__ void ka_keep_if_none(const float2* x, float2* out, const u32* hit, u32 nb,
                                           u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    for (u32 s = 0; s < nb; ++s) if (hit[s]) return;
    out[i] = x[i];
}

// Tone weights a_t exp(2 pi i (r[ky J + t] + r[H J + coil J + t])) per (sample, coil, ky, t),
// r the sample's row uniforms at `off + s per`.
extern "C" __global__ void ka_tone_w(float2* wt, const float* a, u32 nb, u32 c, u32 h, u32 j,
                                     u64 per, u64 off, u64 seed) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = (u64)nb * c * h * j;
    if (i >= n) return;
    u32 t = (u32)(i % j), ky = (u32)(i / j % h);
    u64 plane = i / ((u64)h * j), s = plane / c, coil = plane % c;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    u64 base = off + s * per;
    const float tp = 6.28318530717958647692f;
    float r1 = uniform_f32(k0, k1, base + (u64)ky * j + t);
    float r2 = uniform_f32(k0, k1, base + (u64)h * j + coil * j + t);
    float ph = __fadd_rn(__fmul_rn(r1, tp), __fmul_rn(r2, tp));
    wt[i] = mul_real(cis_f32(ph), a[t]);
}

// The tone sum on the unnormalised FFT y in place: z o + g[s] sum_t wt * tone[t][kx], then o.
extern "C" __global__ void ka_tone_add(float2* y, const float2* wt, const float2* tone,
                                       const float* g, u32 c, u32 h, u32 w, u32 j, u64 total,
                                       float o) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, plane = i / hw;
    u32 r = (u32)(i % hw), ky = ush(r / w, h), kx = ush(r % w, w);
    const float2* wp = wt + (plane * h + ky) * j;
    float2 f = make_float2(0.0f, 0.0f);
    for (u32 t = 0; t < j; ++t) {
        float2 m = cmul(wp[t], tone[(u64)t * w + kx]);
        f = make_float2(__fadd_rn(f.x, m.x), __fadd_rn(f.y, m.y));
    }
    float2 z = ka_true(y[i], r, h, w, o, false);
    y[i] = ka_true(add_alpha(z, mul_real(f, g[plane / c])), r, h, w, o, true);
}

// D25's mirror: out = x + iq conj(x[mirror]) (flip, then roll by 1 - n % 2 on each axis).
extern "C" __global__ void ka_iq_mirror(const float2* x, float2* out, u32 h, u32 w, u64 total,
                                        float iq) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, p0 = i - i % hw;
    u32 r = (u32)(i % hw), y = r / w, xx = r % w;
    u32 my = (h + (1 - h % 2) - 1 - y) % h, mx = (w + (1 - w % 2) - 1 - xx) % w;
    float2 m = x[p0 + (u64)my * w + mx];
    out[i] = add_alpha(x[i], mul_real(make_float2(m.x, -m.y), iq));
}

// D25's DC offset: the centre pixel of every coil plus (dc peak[s], 0) through add_alpha.
extern "C" __global__ void ka_iq_centre(float2* out, const float* peak, u32 nb, u32 c, u32 h,
                                        u32 w, float dc) {
    u32 p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nb * c) return;
    u64 at = (u64)p * h * w + (u64)(h / 2) * w + w / 2;
    out[at] = add_alpha(out[at], make_float2(__fmul_rn(dc, peak[p / c]), 0.0f));
}

// D50 on dead planes: `full` +0; `partial` the unnormalised FFT y's lines ky >= first[s] zeroed
// (others times o o, the pair's scales) in place. Live planes are taken from x by ka_select.
extern "C" __global__ void ka_dropout(float2* y, const float* tab, u32 c, u32 h, u32 w,
                                      u64 total, float s2) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, plane = i / hw;
    if (tab[plane] == 0.0f) return;
    u32 ky = ush((u32)(i % hw) / w, h);
    float first = tab[total / hw + plane / c];
    y[i] = (float)ky >= first ? make_float2(0.0f, 0.0f) : scale2(y[i], s2);
}

// out = dead plane ? (full ? +0 : y) : x.
extern "C" __global__ void ka_select(const float2* x, const float2* y, float2* out,
                                     const float* tab, u32 hw, u64 total, u32 full) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    bool dead = tab[i / hw] != 0.0f;
    out[i] = !dead ? x[i] : full ? make_float2(0.0f, 0.0f) : y[i];
}

// k-space noise on the unnormalised FFT y in place: z o, times the Gaussian window
// exp(gc (fy^2 + fx^2)) when `win` (t: fy[h], fx[w]), plus sigma[s] (n * unit when unit > 0),
// n the stream's normal pair at the host's counters, times o.
extern "C" __global__ void ka_knoise(float2* y, const float* t, const float* sigma, u32 c, u32 h,
                                     u32 w, u64 total, float o, u32 win, float gc, float unit,
                                     u64 seed, u64 stride, u64 off_re, u64 off_im) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, n = (u64)c * hw, s = i / n, plane = i / hw;
    u32 r = (u32)(i % hw), ky = ush(r / w, h), kx = ush(r % w, w);
    float2 z = ka_true(y[i], r, h, w, o, false);
    if (win) {
        float fy = t[ky], fx = t[h + kx];
        float m = expf(__fmul_rn(gc, __fadd_rn(__fmul_rn(fy, fy), __fmul_rn(fx, fx))));
        z = mul_real(z, m);
    }
    u64 j = (plane % c) * hw + (u64)ky * w + kx;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    float2 v = make_float2(normal_f32(k0, k1, s * stride + off_re + j),
                           normal_f32(k0, k1, s * stride + off_im + j));
    if (unit > 0.0f) v = mul_real(v, unit);
    y[i] = ka_true(add_alpha(z, mul_real(v, sigma[s])), r, h, w, o, true);
}

// resolution_snr's sigma in place: f32(θ) rms / den / root2, the host's order.
extern "C" __global__ void ka_res_sigma(float* sigma, u32 nb, float tf, float den, float root2) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < nb) sigma[s] = __fdiv_rn(__fdiv_rn(__fmul_rn(tf, sigma[s]), den), root2);
}

// D45 on the unnormalised FFT y in place: lines ky in [start[s], start[s] + nb) of every coil
// gain sigma[s] sqrt(0.5) (n_re + i n_im), added part by part (the owner's scatter_add); the
// noise of (coil, t, kx) at k span W + t W + kx of the sample's normals. Others times s2.
extern "C" __global__ void ka_burst(float2* y, const float* start, const float* sigma, u32 c,
                                    u32 h, u32 w, u64 total, u32 nb, u32 span, float o, float s2,
                                    float unit, u64 seed, u64 stride, u64 off_re, u64 off_im) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, plane = i / hw, s = plane / c, coil = plane % c;
    u32 r = (u32)(i % hw), ky = ush(r / w, h), kx = ush(r % w, w);
    u32 st = (u32)start[s];
    if (ky < st || ky >= st + nb) {
        y[i] = scale2(y[i], s2);
        return;
    }
    u64 j = (coil * span + (ky - st)) * w + kx;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    float a = normal_f32(k0, k1, s * stride + off_re + j);
    float b = normal_f32(k0, k1, s * stride + off_im + j);
    float g = sigma[s];
    float2 z = ka_true(y[i], r, h, w, o, false);
    z.x = __fadd_rn(z.x, __fmul_rn(__fmul_rn(a, unit), g));
    z.y = __fadd_rn(z.y, __fmul_rn(__fmul_rn(b, unit), g));
    y[i] = ka_true(z, r, h, w, o, true);
}

// dst[p][x][y] = src[p][y][x] over `rows x cols` planes.
extern "C" __global__ void ka_transpose(const float2* src, float2* dst, u32 rows, u32 cols,
                                        u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 rc = (u64)rows * cols, p = i / rc;
    u32 r = (u32)(i % rc), x = r / rows, yy = r % rows;
    dst[i] = src[p * rc + (u64)yy * cols + x];
}

// gradient_delay on the column FFT t ([p][x][raw row]) in place: times
// exp(i ((c sgn) (x - W/2)) / W), sgn = +1 on odd centred ky, then s (the pair's scale).
extern "C" __global__ void ka_gdelay(float2* t, u32 h, u32 w, u64 total, float c, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 r = (u32)(i % ((u64)h * w)), x = r / h, ky = ush(r % h, h);
    float sg = (ky & 1) ? 1.0f : -1.0f;
    float ph = __fdiv_rn(__fmul_rn(__fmul_rn(c, sg), __fsub_rn((float)x, (float)(w / 2))),
                         (float)w);
    t[i] = mul_real(cmul(t[i], cis_f32(ph)), s);
}
