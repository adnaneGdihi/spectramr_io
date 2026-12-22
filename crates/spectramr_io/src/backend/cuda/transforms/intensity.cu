
// ---- Intensity stages (transforms/cuda/intensity.rs) on (B, C, X, Y, Z) float32 ----
// Every rounding the host makes is an explicit-rounding intrinsic, so nothing contracts.

// Noise (transforms/intensity.rs add_noise): x + (z std + mean), z the item stream's float32
// normal at the element's flat index; `neg` subtracts it. ms per item: mean, std.
extern "C" __global__ void in_noise(const float* x, float* out, const u64* seeds,
                                    const float* ms, u64 per, u64 total, u32 neg) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 item = i / per;
    u64 seed = seeds[item];
    float z = normal_f32((u32)seed, (u32)(seed >> 32), i % per);
    float n = __fadd_rn(__fmul_rn(z, ms[2 * item + 1]), ms[2 * item]);
    out[i] = rt_canon(__fadd_rn(x[i], neg ? -n : n));
}

// x^p with elementwise.rs's Unary::Pow fast paths (mode 1..6), then CUDA powf on the float32
// exponent, as torch's pow: not bitwise to the host's pow_row (owner ruling 2026-12-11; the bound
// is in tests/test_powpos_cuda.py).
__device__ __forceinline__ int in_pow_mode(double p) {
    return p == 2.0 ? 1 : p == 3.0 ? 2 : p == 0.5 ? 3 : p == -0.5 ? 4 : p == -1.0 ? 5
         : p == -2.0 ? 6 : 0;
}

__device__ __forceinline__ float in_pow_m(float x, int m, float g) {
    switch (m) {
        case 1: return __fmul_rn(x, x);
        case 2: return __fmul_rn(__fmul_rn(x, x), x);
        case 3: return __fsqrt_rn(x);
        case 4: return __fdiv_rn(1.0f, __fsqrt_rn(x));
        case 5: return __fdiv_rn(1.0f, x);
        case 6: return __fdiv_rn(1.0f, __fmul_rn(x, x));
        default: return powf(x, g);
    }
}

__device__ __forceinline__ float in_pow(float x, double p) {
    return in_pow_m(x, in_pow_mode(p), __double2float_rn(p));
}

// One lane of in_gamma: its output, and its sign and NaN flags.
__device__ __forceinline__ float in_gamma_lane(float v, int m, float g, u32 invert, int* neg,
                                               int* nan) {
    *neg |= v < 0.0f;
    *nan |= v != v;
    float o = in_pow_m(v, m, g);
    return rt_canon(invert ? __fmul_rn(v, o) : o);
}

// Gamma (transforms/intensity.rs gamma) per channel segment, p = gamma (1 - gamma inverted), in
// one pass: x^p (x x^p inverted) on every lane, while flags[2 s] / flags[2 s + 1] (zeroed by the
// caller) collect whether the segment holds a negative lane / a NaN. The host takes
// sign(x) |x|^p when the segment's minimum is negative (a NaN is that minimum); that differs from
// x^p only on lanes that are not positive, which in_gamma_fix rewrites.
// Four lanes per thread (one float4 when aligned), as torch's elementwise kernels vectorise: one
// lane per thread left the P100 at 1.35x torch's time on the same powf.
extern "C" __global__ void in_gamma(const float* x, float* out, const double* p, u32* flags,
                                    u64 per, u64 total, u32 invert) {
    // grid (blocks over per / 4, segments): every block lies in one segment.
    u64 j = 4 * ((u64)blockIdx.x * blockDim.x + threadIdx.x), s = blockIdx.y;
    (void)total;
    double pd = p[s];
    int m = in_pow_mode(pd), neg = 0, nan = 0;
    float g = __double2float_rn(pd);
    const float* xs = x + s * per;
    float* os = out + s * per;
    bool vec = j + 3 < per && ((unsigned long long)(xs + j) & 15) == 0 &&
               ((unsigned long long)(os + j) & 15) == 0;
    if (vec) {
        float4 v = *reinterpret_cast<const float4*>(xs + j), r;
        r.x = in_gamma_lane(v.x, m, g, invert, &neg, &nan);
        r.y = in_gamma_lane(v.y, m, g, invert, &neg, &nan);
        r.z = in_gamma_lane(v.z, m, g, invert, &neg, &nan);
        r.w = in_gamma_lane(v.w, m, g, invert, &neg, &nan);
        *reinterpret_cast<float4*>(os + j) = r;
    } else {
        for (u64 k = j; k < per && k < j + 4; ++k)
            os[k] = in_gamma_lane(xs[k], m, g, invert, &neg, &nan);
    }
    neg = __syncthreads_or(neg);
    nan = __syncthreads_or(nan);
    if (threadIdx.x == 0 && neg) atomicOr(flags + 2 * s, 1u);
    if (threadIdx.x == 0 && nan) atomicOr(flags + 2 * s + 1, 1u);
}

// The signed segments' lanes that are not positive: sign(x) |x|^p (times x inverted). A segment
// that is not signed returns at once. grid (parts, segments), grid-strided over per.
extern "C" __global__ void in_gamma_fix(const float* x, float* out, const double* p,
                                        const u32* flags, u64 per, u32 invert) {
    u64 s = blockIdx.y;
    if (!flags[2 * s] || flags[2 * s + 1]) return;
    const float* xs = x + s * per;
    float* os = out + s * per;
    for (u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x; j < per;
         j += (u64)gridDim.x * blockDim.x) {
        float v = xs[j];
        if (v > 0.0f) continue;
        float sg = (float)((int)(0.0f < v) - (int)(v < 0.0f));
        float o = __fmul_rn(sg, in_pow(fabsf(v), p[s]));
        os[j] = rt_canon(invert ? __fmul_rn(v, o) : o);
    }
}

// RandomBrightness x f, RandomContrast (x - m) f + m, m the item mean (float32, from sum).
extern "C" __global__ void in_scale(const float* x, float* out, const float* f,
                                    const double* sum, u64 per, u64 total, u32 contrast) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / per;
    float v = x[i], k = f[s];
    if (!contrast) { out[i] = rt_canon(__fmul_rn(v, k)); return; }
    float m = (float)__ddiv_rn(sum[s], (double)per);
    out[i] = rt_canon(__fadd_rn(__fmul_rn(__fsub_rn(v, m), k), m));
}

// center[s] = sum[s] / n in float64 (reduce.rs std's unrounded centre).
// `count` (per segment, or null for `n`): a masked item's selected values.
extern "C" __global__ void in_center(const double* sum, u64 n, const u32* count, u32 nseg,
                                     double* center) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < nseg) center[s] = __ddiv_rn(sum[s], (double)(count ? (u64)count[s] : n));
}

// The step table of a z-score: mean (rounded once), std (unbiased, rounded once) plus eps in
// float32 when eps is finite; std == 0 without eps copies the input (skip). sv: 6 per segment.
extern "C" __global__ void in_prep_z(const double* center, const double* ss, u64 n0,
                                     const u32* count, u32 nseg, double eps, int* status,
                                     float* sv) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    u64 n = count ? (u64)count[s] : n0;
    float sd = n > 1 ? (float)__dsqrt_rn(__ddiv_rn(ss[s], (double)(n - 1))) : RT_NAN_F;
    bool skip = false;
    if (isfinite(eps)) sd = __fadd_rn(sd, (float)eps);
    else skip = sd == 0.0f;
    float* v = sv + 6 * s;
    v[0] = (float)center[s]; v[1] = sd; v[2] = 1.f; v[3] = 0.f; v[4] = 3.f;
    v[5] = skip ? 1.f : 0.f;
    if (status) status[s] = skip ? 1 : 0;
}

// The step table of a min-max map from mm (lo, hi): (x - lo) / (hi - lo) * mul + add, the input
// copied when hi - lo < floor (UnitRange, normalize_minmax) or == 0 (floor = 0, RescaleIntensity),
// or when the item's mask selects nothing (`count`, or null). With `st`, each item's
// RescaleIntensity warning code (rescale_mask.rs): -1 for an empty mask, -2 for a constant item.
extern "C" __global__ void in_prep_mm(const float* mm, u32 nseg, float mul, float add,
                                      float floor, u32 strict, const u32* count, float* sv,
                                      int* st) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    float lo = mm[2 * s], r = __fsub_rn(mm[2 * s + 1], lo);
    float* v = sv + 6 * s;
    bool empty = count && count[s] == 0, flat = strict ? (r == floor) : (r < floor);
    v[0] = lo; v[1] = r; v[2] = mul; v[3] = add; v[4] = 15.f;
    v[5] = (empty || flat) ? 1.f : 0.f;
    if (st) st[s] = empty ? -1 : (flat ? -2 : 0);
}

// out = steps(src) per segment from sv (sub, div, mul, add, mask bits 1/2/4/8, skip); a skipped
// segment copies x instead. grid (blocks over per / 4, segments): each thread owns 4
// consecutive lanes, through float4 when the segment and the three buffers are 16-byte aligned.
__device__ __forceinline__ float in_step(float y, const float* v, unsigned m) {
    if (m & 1) y = __fsub_rn(y, v[0]);
    if (m & 2) y = __fdiv_rn(y, v[1]);
    if (m & 4) y = __fmul_rn(y, v[2]);
    if (m & 8) y = __fadd_rn(y, v[3]);
    return rt_canon(y);
}
extern "C" __global__ void in_steps(const float* src, const float* x, float* out, const float* sv,
                                    u64 per, u32 vec) {
    u64 j = 4 * ((u64)blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= per) return;
    u64 i = (u64)blockIdx.y * per + j;
    const float* v = sv + 6 * blockIdx.y;
    bool skip = v[5] != 0.0f;  // ZNormalization of a constant item, an empty mask: copy x
    const float* from = skip ? x : src;
    unsigned m = skip ? 0u : (unsigned)v[4];
    if (vec) {
        float4 a = *(const float4*)(from + i);
        if (!skip) a = make_float4(in_step(a.x, v, m), in_step(a.y, v, m), in_step(a.z, v, m),
                                   in_step(a.w, v, m));
        *(float4*)(out + i) = a;
        return;
    }
    u64 e = j + 4 < per ? j + 4 : per;
    for (u64 k = j; k < e; ++k, ++i) out[i] = skip ? x[i] : in_step(src[i], v, m);
}

// numpy's percentile cut-offs (quantile.rs lerp_numpy) from the two order-statistic pairs and
// the host's weights; a NaN anywhere in the segment (mm) makes both NaN. cut: 2 per segment.
__device__ __forceinline__ double in_lerp_np(float a, float b, double t) {
    double d = (double)__fsub_rn(b, a);
    return t >= 0.5 ? __dsub_rn((double)b, __dmul_rn(d, __dsub_rn(1.0, t)))
                    : __dadd_rn((double)a, __dmul_rn(d, t));
}
// A masked call passes its selected values' NaN flags `nanf` and per-segment weights `tv`
// (2 per segment); otherwise NaN comes from the item's min `mm` and the weights are t0, t1.
extern "C" __global__ void in_cut(const float* s0, const float* s1, const float* mm,
                                  const u32* nanf, double t0, double t1, const double* tv,
                                  u32 nseg, double* cut) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    bool nan = nanf ? nanf[s] != 0 : isnan(mm[2 * s]);
    if (tv) { t0 = tv[s]; t1 = tv[nseg + s]; }
    double q = RT_NAN_D;
    cut[2 * s] = nan ? q : in_lerp_np(s0[2 * s], s0[2 * s + 1], t0);
    cut[2 * s + 1] = nan ? q : in_lerp_np(s1[2 * s], s1[2 * s + 1], t1);
}

// np.clip in float64 (a NaN value or bound gives NaN), rounded to float32.
extern "C" __global__ void in_clip(const float* x, float* out, const double* cut, u64 per,
                                   u64 total) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, i = s * per + j;
    (void)total;
    if (j >= per) return;
    double lo = cut[2 * s], hi = cut[2 * s + 1], f = (double)x[i];
    if (isnan(lo) || isnan(hi)) { out[i] = RT_NAN_F; return; }
    out[i] = rt_canon((float)(isnan(f) ? f : fmin(fmax(f, lo), hi)));
}

// ImageNormalization's magnitude (normalize.rs), mlen per item into m, by mode: 0 |x| of a real
// item, 1 its stacked pairs' sqrt(re^2 + im^2 + eps) ((pre, 2, post)), 2 the modulus of an
// interleaved complex64 item.
extern "C" __global__ void in_mag(const float* x, float* m, u64 per, u64 mlen, u64 post,
                                  u32 nseg, float eps, u32 mode) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= mlen * nseg) return;
    if (mode == 2) { m[g] = hypot_cr(x[2 * g], x[2 * g + 1]); return; }
    u64 s = g / mlen, i = g % mlen;
    const float* v = x + s * per;
    if (!mode) { m[g] = fabsf(v[i]); return; }
    u64 p = i / post, j = i % post;
    float a = v[2 * p * post + j], b = v[(2 * p + 1) * post + j];
    m[g] = __fsqrt_rn(__fadd_rn(__fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)), eps));
}

// The percentile scale: lerp_torch (fused) of the two order statistics at weight w, NaN when the
// selected magnitudes hold one, clamped below at floor (a NaN stays).
extern "C" __global__ void in_qscale(const float* st, const u32* nan, float w, float floor,
                                     u32 nseg, float* scale) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    float lo = st[2 * s], hi = st[2 * s + 1], d = __fsub_rn(hi, lo);
    float q = fabsf(w) < 0.5f ? __fmaf_rn(w, d, lo) : __fmaf_rn(__fsub_rn(w, 1.f), d, hi);
    if (nan[s]) q = RT_NAN_F;
    scale[s] = !isnan(q) && q < floor ? floor : q;
}

__device__ __forceinline__ float in_clamp(float v, float l, float h) {
    if (isnan(v)) return v;
    float y = v < l ? l : v;
    return y > h ? h : y;
}

// norm::divide: x / scale, then the range steps (mode bits: 1 clamp to [0, 1], 2 times mul,
// 4 plus add, 8 clamp to [add, add + mul]); bad[s] is set when an output is NaN.
extern "C" __global__ void in_div(const float* x, float* out, const float* scale, u64 per,
                                  u64 total, float mul, float add, float hi, u32 mode, u32* bad) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / per;
    float y = __fdiv_rn(x[i], scale[s]);
    if (mode & 1) y = in_clamp(y, 0.f, 1.f);
    if (mode & 2) y = __fmul_rn(y, mul);
    if (mode & 4) y = __fadd_rn(y, add);
    if (mode & 8) y = in_clamp(y, add, hi);
    out[i] = rt_canon(y);
    if (isnan(y)) atomicOr(bad + s, 1u);
}

// norm::divide of complex64 by the item's scale: map.rs's CStep::Div, then under `shift` CStep::Mul
// and CStep::Add. torch's products with the operand's zero imaginary part are kept: through them a
// non-finite part reaches its partner. bad[s] is set when a part is NaN.
extern "C" __global__ void in_cdiv(const float2* x, float2* out, const float* scale, u64 per,
                                   u64 total, float mul, float add, u32 shift, u32* bad) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 s = i / per;
    float c = scale[s], re = x[i].x, im = x[i].y, a, b;
    if (c == 0.f) {
        a = __fdiv_rn(re, 0.f);
        b = __fdiv_rn(im, 0.f);
    } else {
        float rat = __fdiv_rn(0.f, c), scl = __fdiv_rn(1.f, __fadd_rn(c, __fmul_rn(0.f, rat)));
        a = __fmul_rn(__fadd_rn(re, __fmul_rn(im, rat)), scl);
        b = __fmul_rn(__fsub_rn(im, __fmul_rn(re, rat)), scl);
    }
    if (shift) {
        re = a;
        im = b;
        a = __fadd_rn(__fsub_rn(__fmul_rn(re, mul), __fmul_rn(im, 0.f)), add);
        b = __fadd_rn(__fadd_rn(__fmul_rn(re, 0.f), __fmul_rn(im, mul)), 0.f);
    }
    out[i] = make_float2(rt_canon(a), rt_canon(b));
    if (isnan(a) || isnan(b)) atomicOr(bad + s, 1u);
}

// map::nan_repair on a segment that holds a NaN: nan_to_num(fill, float32 max, lowest).
extern "C" __global__ void in_repair(float* out, const u32* bad, u64 per, u64 total, float fill) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total || !bad[i / per]) return;
    float v = out[i];
    out[i] = isnan(v) ? fill : isinf(v) ? (v > 0 ? 3.402823466e+38f : -3.402823466e+38f) : v;
}
