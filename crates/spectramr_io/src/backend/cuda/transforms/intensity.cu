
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

// in_gamma when no segment's exponent takes a fast path (the launch checks): powf on the float32
// exponent pf[s], invert fixed per instantiation, and the NaN canonicalisation and the sign and
// NaN flags only on a lane that is not positive, the one lane powf can turn into a NaN. Flags
// go through one warp vote instead of in_gamma's block barrier, which cost 0.7 ms at B = 32.
template <int INV>
__device__ __forceinline__ void in_gamma_g(const float* x, float* out, const float* pf,
                                           u32* flags, u64 per) {
    u64 j = 4 * ((u64)blockIdx.x * blockDim.x + threadIdx.x), s = blockIdx.y;
    float g = pf[s];
    const float* xs = x + s * per;
    float* os = out + s * per;
    int odd = 0;
    bool vec = j + 3 < per && ((unsigned long long)(xs + j) & 15) == 0 &&
               ((unsigned long long)(os + j) & 15) == 0;
    float v[4] = {1.0f, 1.0f, 1.0f, 1.0f}, r[4];
    int n = vec ? 4 : (j < per ? (int)min((u64)4, per - j) : 0);
    if (vec) {
        float4 q = *reinterpret_cast<const float4*>(xs + j);
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
    } else {
        for (int k = 0; k < n; ++k) v[k] = xs[j + k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float o = powf(v[k], g);
        if (INV) o = __fmul_rn(v[k], o);
        if (!(v[k] > 0.0f)) { odd = 1; o = rt_canon(o); }
        r[k] = o;
    }
    if (vec) {
        *reinterpret_cast<float4*>(os + j) = make_float4(r[0], r[1], r[2], r[3]);
    } else {
        for (int k = 0; k < n; ++k) os[j + k] = r[k];
    }
    if (__any_sync(0xffffffffu, odd)) {
        int neg = 0, nan = 0;
        for (int k = 0; k < n; ++k) { neg |= v[k] < 0.0f; nan |= v[k] != v[k]; }
        neg = __any_sync(0xffffffffu, neg);
        nan = __any_sync(0xffffffffu, nan);
        if ((threadIdx.x & 31) == 0 && neg) atomicOr(flags + 2 * s, 1u);
        if ((threadIdx.x & 31) == 0 && nan) atomicOr(flags + 2 * s + 1, 1u);
    }
}

extern "C" __global__ void in_gamma_g0(const float* x, float* out, const float* pf, u32* flags,
                                       u64 per) {
    in_gamma_g<0>(x, out, pf, flags, per);
}

extern "C" __global__ void in_gamma_g1(const float* x, float* out, const float* pf, u32* flags,
                                       u64 per) {
    in_gamma_g<1>(x, out, pf, flags, per);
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
