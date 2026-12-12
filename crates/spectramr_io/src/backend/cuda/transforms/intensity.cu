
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

// x^p with elementwise.rs's Unary::Pow fast paths; the general power in float64, rounded once.
// pow_pos and powf on the lanes pow_fast leaves, out of line so the rare path costs the common
// one no registers.
__device__ __noinline__ float in_pow_slow(float x, float g) {
    double gd = (double)g;
    if (x > 0.0f && x < RT_INF_F) {
        double y = __dmul_rn(gd, pp_ln_f32(x));
        if (fabs(y) < 700.0) return __double2float_rn(pp_exp_f64(y));
    }
    return powf(x, g);
}

__device__ __forceinline__ float in_pow(float x, double p, const PfTab* tab) {
    if (p == 2.0) return __fmul_rn(x, x);
    if (p == 3.0) return __fmul_rn(__fmul_rn(x, x), x);
    if (p == 0.5) return __fsqrt_rn(x);
    if (p == -0.5) return __fdiv_rn(1.0f, __fsqrt_rn(x));
    if (p == -1.0) return __fdiv_rn(1.0f, x);
    if (p == -2.0) return __fdiv_rn(1.0f, __fmul_rn(x, x));
    // kernels/math/powpos.rs::pow_row, the CPU gamma owner, with its domain test verbatim: g is
    // the float32 exponent; pow_pos where x is positive and finite and |g ln x| < 700, powf on
    // the lanes outside (zero, infinities, NaN, negatives, overflow), as the host keeps libm's.
    float g = __double2float_rn(p);
    if (x > 0.0f && x < RT_INF_F) {
        bool fast;
        float v = pow_fast(x, (double)g, tab, &fast);
        if (fast) return v;
    }
    return in_pow_slow(x, g);
}

// Gamma's sign test per channel segment (zeroed by the caller): flags[2 s] when a lane is negative,
// flags[2 s + 1] when one is NaN. The host tests reduce::min < 0, and a NaN is that minimum.
extern "C" __global__ void in_gamma_sign(const float* x, u64 per, u32* flags) {
    const float* s = x + (u64)blockIdx.y * per;
    int neg = 0, nan = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < per;
         i += (u64)gridDim.x * blockDim.x) {
        float v = s[i];
        neg |= v < 0.0f;
        nan |= v != v;
    }
    neg = __syncthreads_or(neg);
    nan = __syncthreads_or(nan);
    if (threadIdx.x == 0 && neg) atomicOr(flags + 2 * blockIdx.y, 1u);
    if (threadIdx.x == 0 && nan) atomicOr(flags + 2 * blockIdx.y + 1, 1u);
}

// Gamma (transforms/intensity.rs gamma) per channel segment: p = gamma (1 - gamma inverted);
// sign(x) |x|^p when the channel's minimum is negative (in_gamma_sign), else x^p; invert gives
// x x^p.
extern "C" __global__ void in_gamma(const float* x, float* out, const double* p, const u32* flags,
                                    u64 per, u64 total, u32 invert) {
    // grid (blocks over per, segments).
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, i = s * per + j;
    (void)total;
    __shared__ PfTab tab;
    pf_load(&tab);
    if (j >= per) return;
    float v = x[i], o;
    if (flags[2 * s] && !flags[2 * s + 1]) {
        float sg = (float)((int)(0.0f < v) - (int)(v < 0.0f));
        o = __fmul_rn(sg, in_pow(fabsf(v), p[s], &tab));
    } else {
        o = in_pow(v, p[s], &tab);
    }
    out[i] = rt_canon(invert ? __fmul_rn(v, o) : o);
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
extern "C" __global__ void in_center(const double* sum, u64 n, u32 nseg, double* center) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < nseg) center[s] = __ddiv_rn(sum[s], (double)n);
}

// The step table of a z-score: mean (rounded once), std (unbiased, rounded once) plus eps in
// float32 when eps is finite; std == 0 without eps copies the input (skip). sv: 6 per segment.
extern "C" __global__ void in_prep_z(const double* center, const double* ss, u64 n, u32 nseg,
                                     double eps, int* status, float* sv) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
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
// copied when hi - lo < floor (UnitRange, normalize_minmax) or == 0 (floor = 0, RescaleIntensity).
extern "C" __global__ void in_prep_mm(const float* mm, u32 nseg, float mul, float add,
                                      float floor, u32 strict, float* sv) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    float lo = mm[2 * s], r = __fsub_rn(mm[2 * s + 1], lo);
    float* v = sv + 6 * s;
    v[0] = lo; v[1] = r; v[2] = mul; v[3] = add; v[4] = 15.f;
    v[5] = strict ? (r == floor) : (r < floor);
}

// out = steps(src) per segment from sv (sub, div, mul, add, mask bits 1/2/4/8, skip); a skipped
// segment copies x instead.
// grid (blocks over per, segments): the segment from blockIdx.y, no 64-bit division per element.
extern "C" __global__ void in_steps(const float* src, const float* x, float* out, const float* sv,
                                    u64 per, u64 total) {
    u64 j = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= per) return;
    u64 i = (u64)blockIdx.y * per + j;
    (void)total;
    const float* v = sv + 6 * blockIdx.y;
    // 2: a segment the host raises on (ZNormalization of a constant item) is written NaN.
    if (v[5] != 0.0f) { out[i] = x[i]; return; }
    unsigned m = (unsigned)v[4];
    float y = src[i];
    if (m & 1) y = __fsub_rn(y, v[0]);
    if (m & 2) y = __fdiv_rn(y, v[1]);
    if (m & 4) y = __fmul_rn(y, v[2]);
    if (m & 8) y = __fadd_rn(y, v[3]);
    out[i] = rt_canon(y);
}

// numpy's percentile cut-offs (quantile.rs lerp_numpy) from the two order-statistic pairs and
// the host's weights; a NaN anywhere in the segment (mm) makes both NaN. cut: 2 per segment.
__device__ __forceinline__ double in_lerp_np(float a, float b, double t) {
    double d = (double)__fsub_rn(b, a);
    return t >= 0.5 ? __dsub_rn((double)b, __dmul_rn(d, __dsub_rn(1.0, t)))
                    : __dadd_rn((double)a, __dmul_rn(d, t));
}
extern "C" __global__ void in_cut(const float* s0, const float* s1, const float* mm, double t0,
                                  double t1, u32 nseg, double* cut) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nseg) return;
    bool nan = isnan(mm[2 * s]);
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

// ImageNormalization's magnitude (normalize.rs real_magnitude): |x| (abs), or the stacked pairs
// sqrt(re^2 + im^2 + eps) of each (pre, 2, post) item. m holds mlen per item.
extern "C" __global__ void in_mag(const float* x, float* m, u64 per, u64 mlen, u64 post,
                                  u32 nseg, float eps, u32 pairs) {
    u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= mlen * nseg) return;
    u64 s = g / mlen, i = g % mlen;
    const float* v = x + s * per;
    if (!pairs) { m[g] = fabsf(v[i]); return; }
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

// map::nan_repair on a segment that holds a NaN: nan_to_num(fill, float32 max, lowest).
extern "C" __global__ void in_repair(float* out, const u32* bad, u64 per, u64 total, float fill) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total || !bad[i / per]) return;
    float v = out[i];
    out[i] = isnan(v) ? fill : isinf(v) ? (v > 0 ? 3.402823466e+38f : -3.402823466e+38f) : v;
}
