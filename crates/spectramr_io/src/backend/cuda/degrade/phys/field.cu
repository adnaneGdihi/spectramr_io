// ---- physics-field ops (degrade/cuda/phys): field synthesis, per-sample reductions, apply ----
// Every float operation the host rounds is an explicit-rounding intrinsic (this module compiles
// with NVRTC's default --fmad=true), so only libm-against-CUDA transcendentals move a value.
#define PRB 256
#define FM __fmul_rn
#define FA __fadd_rn
#define FS __fsub_rn
#define FD __fdiv_rn

// Per-element atomics on one per-sample address serialise at the L2; a full warp whose lanes share
// the address combines first (max, min, or and integer add are order-free, so no bit moves).
__device__ __forceinline__ bool warp_shared(const void* p) {
    if (__activemask() != 0xffffffffu) return false;
    unsigned long long a = (unsigned long long)p;
    return __all_sync(0xffffffffu, __shfl_sync(0xffffffffu, a, 0) == a);
}
__device__ __forceinline__ u32 lane_id() {
    u32 l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}
#define WARP_ATOMIC(name, op, atom)                                                     \
    __device__ __forceinline__ void name(u32* p, u32 v) {                               \
        if (!warp_shared(p)) { atom(p, v); return; }                                    \
        for (int o = 16; o; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));      \
        if (lane_id() == 0) atom(p, v);                                                 \
    }
__device__ __forceinline__ u32 or_u32(u32 a, u32 b) { return a | b; }
WARP_ATOMIC(warp_max, max, atomicMax)
WARP_ATOMIC(warp_min, min, atomicMin)
WARP_ATOMIC(warp_or, or_u32, atomicOr)
__device__ __forceinline__ void warp_count(u32* p, bool set) {
    if (!warp_shared(p)) { if (set) atomicAdd(p, 1u); return; }
    u32 n = __popc(__ballot_sync(0xffffffffu, set));
    if (lane_id() == 0 && n) atomicAdd(p, n);
}

// torch's complex multiply by the real (m, 0): signed zeros and 0 * inf kept.
__device__ __forceinline__ float2 pmul_real(float2 z, float m) {
    return make_float2(FS(FM(z.x, m), FM(z.y, 0.0f)), FA(FM(z.x, 0.0f), FM(z.y, m)));
}

// polar(1, angle(z)) as kernels/math/phasor.rs: z / |z| in float64, each quotient rounded once;
// a zero or non-finite z by the atan2 / sincos chain.
__device__ __forceinline__ float2 unit_phasor(float2 z) {
    double re = (double)z.x, im = (double)z.y;
    double m = __dsqrt_rn(DA(DM(re, re), DM(im, im)));
    if (m > 0.0 && m < __longlong_as_double(0x7ff0000000000000LL))
        return make_float2((float)__ddiv_rn(re, m), (float)__ddiv_rn(im, m));
    float s, c;
    sincosf(atan2f(z.y, z.x), &s, &c);
    return make_float2(c, s);
}

// Order-preserving u32 key of a float (min/max by atomics; exact, so deterministic).
__device__ __forceinline__ u32 fkey(float v) {
    u32 b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float funkey(u32 k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// smooth_field's float64 angle-addition terms: per sample and mode, the column term
// (sin, cos)(pi (fx x)) for each x and the row term (sin, cos)(pi (fy y) + phi) for each y.
// tab: [b][(h + w)][k] of double2; modes from 4 uniforms each (smooth.rs).
extern "C" __global__ void ph_sm_tab(const float* uni, u32 b, u32 k, u32 h, u32 w, float maxc,
                                     const float* ys, const float* xs, double2* tab) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 per = (u64)(h + w) * k;
    if (i >= per * b) return;
    u32 s = (u32)(i / per), r = (u32)(i % per), m = r % k, p = r / k;
    const float* q = uni + (u64)s * 4 * k + 4 * m;
    const double pi = (double)3.14159265358979323846f;
    double sn, cs;
    if (p < w) {
        float fx = FM(FS(FM(2.0f, q[2]), 1.0f), maxc);
        double a = DM(pi, DM((double)fx, (double)xs[p]));
        fd_sincos(a, &sn, &cs);
    } else {
        float fy = FM(FS(FM(2.0f, q[1]), 1.0f), maxc);
        float ph = FM((float)6.283185307179586, q[3]);
        double a = DA(DM(pi, DM((double)fy, (double)ys[p - w])), (double)ph);
        fd_sincos(a, &sn, &cs);
    }
    tab[i] = make_double2(sn, cs);
}

// The unnormalised field sum_m f32(ca cb - sa sb) in mode order, and its |peak| bits per sample
// (a NaN's bits exceed +inf's, so a NaN wins as peak_abs keeps it).
extern "C" __global__ void ph_sm_field(const double2* tab, u32 b, u32 k, u32 h, u32 w, float* f,
                                       u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= hw * b) return;
    u32 s = (u32)(i / hw), p = (u32)(i % hw), y = p / w, x = p % w;
    const double2* t = tab + (u64)s * (h + w) * k;
    float v = 0.0f;
    for (u32 m = 0; m < k; ++m) {
        double2 c = t[(u64)x * k + m], r = t[(u64)(w + y) * k + m];
        v = FA(v, (float)DS(DM(c.y, r.y), DM(c.x, r.x)));
    }
    f[i] = v;
    warp_max(peak + s, __float_as_uint(fabsf(v)));
}

// f /= peak_abs (floored at `fl`, a NaN peak kept), in place.
extern "C" __global__ void ph_div_peak(float* f, const u32* peak, u32 b, u64 hw, float fl) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * b) return;
    float top = __uint_as_float(peak[i / hw]);
    if (!(isnan(top) || top >= fl)) top = fl;
    f[i] = FD(f[i], top);
}

// Per-sample (min, max) keys of f; mm[2 s] min key, mm[2 s + 1] max key, nan[s] set on a NaN.
extern "C" __global__ void ph_minmax(const float* f, u32 b, u64 hw, u32* mm, u32* nan) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * b) return;
    u64 s = i / hw;
    float v = f[i];
    bool bad = isnan(v);
    u32 key = bad ? 0u : fkey(v);
    warp_or(nan + s, bad ? 1u : 0u);
    warp_min(mm + 2 * s, bad ? 0xffffffffu : key);
    warp_max(mm + 2 * s + 1, key);
}

// out = x * f: f holds one plane per `per` consecutive (sample, coil) planes of `hw`. Complex x
// through torch's complex-by-real multiply; a real x as x f, or |x f| (`absval`, a gather op's
// lifted magnitude).
extern "C" __global__ void ph_mul(const void* x, void* out, const float* f, u64 hw, u32 per,
                                  u64 total, u32 real, u32 absval) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float m = f[(i / hw / per) * hw + i % hw];
    if (real) {
        float v = FM(((const float*)x)[i], m);
        ((float*)out)[i] = absval ? fabsf(v) : v;
    } else {
        ((float2*)out)[i] = pmul_real(((const float2*)x)[i], m);
    }
}

// object_support's per-pixel coil maximum of |x| (hypot, or |v| for a real x) with NaN sticky,
// and its per-sample peak bits.
extern "C" __global__ void ph_supmag(const void* x, u32 real, u32 b, u32 c, u64 hw, float* mag,
                                     u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * b) return;
    u64 s = i / hw, p = i % hw;
    float m = 0.0f;
    for (u32 k = 0; k < c; ++k) {
        u64 at = (s * c + k) * hw + p;
        float v;
        if (real) {
            v = fabsf(((const float*)x)[at]);
        } else {
            float2 z = ((const float2*)x)[at];
            v = hypot_cr(z.x, z.y);
        }
        if (k == 0 || isnan(v) || (!isnan(m) && v > m)) m = v;
    }
    mag[i] = m;
    warp_max(peak + s, __float_as_uint(m));
}

// The support bit: mag > 0.05 peak_abs(floor `fl`).
__device__ __forceinline__ float sup_bit(float m, u32 pk, float fl) {
    float top = __uint_as_float(pk);
    if (!(isnan(top) || top >= fl)) top = fl;
    return m > FM(0.05f, top) ? 1.0f : 0.0f;
}

// Fixed-order float64 partials per sample of (sum f32(a w), sum w) over the support bits:
// grid (PRB, b), each block a strided tree reduction; `fp` full planes (1: shared, else per sample).
extern "C" __global__ void ph_sup_sums(const float* full, u32 fp, const float* mag,
                                       const u32* peak, u64 hw, float fl, double2* part) {
    __shared__ double2 red[256];
    u32 s = blockIdx.y;
    const float* f = full + (fp > 1 ? (u64)s * hw : 0);
    double a = 0.0, n = 0.0;
    for (u64 p = (u64)blockIdx.x * blockDim.x + threadIdx.x; p < hw; p += (u64)gridDim.x * blockDim.x) {
        float wt = sup_bit(mag[(u64)s * hw + p], peak[s], fl);
        a = DA(a, (double)FM(f[p], wt));
        n = DA(n, (double)wt);
    }
    red[threadIdx.x] = make_double2(a, n);
    __syncthreads();
    for (u32 st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            double2 o = red[threadIdx.x + st];
            red[threadIdx.x] = make_double2(DA(red[threadIdx.x].x, o.x), DA(red[threadIdx.x].y, o.y));
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) part[(u64)s * PRB + blockIdx.x] = red[0];
}

// calibrated_kappa's mean per sample: f32(sum) / max(f32(count), 1), partials in block order.
extern "C" __global__ void ph_sup_mean(const double2* part, u32 b, float* mean) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    double a = 0.0, n = 0.0;
    for (u32 k = 0; k < PRB; ++k) {
        a = DA(a, part[(u64)s * PRB + k].x);
        n = DA(n, part[(u64)s * PRB + k].y);
    }
    mean[s] = FD((float)a, fmaxf((float)n, 1.0f));
}

// transmit_signal.rs `Signal::ratio`: mode 0 spin echo, 1 GRE, 2 GRE with the Ernst factor.
__device__ __forceinline__ float signal_ratio(float k, u32 mode, float alpha, float sin_a,
                                              float e1, float norm) {
    if (mode == 0) {
        float exc = sinf(FM(k, (float)1.5707963267948966));
        float r = sinf(FD(FM(k, (float)3.141592653589793), 2.0f));
        return FM(exc, FM(r, r));
    }
    float ak = FM(alpha, k);
    if (mode == 1) return FD(sinf(ak), sin_a);
    float ernst = FD(sinf(ak), FS(1.0f, FM(e1, cosf(ak))));
    return FD(FM(ernst, norm), sin_a);
}

// The ratio of the calibrated kappa (`mean` given) or of the kappa map itself (`mean` null).
extern "C" __global__ void ph_ratio(const float* full, u32 fp, const float* mag, const u32* peak,
                                    const float* mean, u32 b, u64 hw, float theta, float fl,
                                    u32 mode, float alpha, float sin_a, float e1, float norm,
                                    float* ratio) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * b) return;
    float k;
    if (mean) {
        u64 s = i / hw, p = i % hw;
        float a = full[(fp > 1 ? s * hw : 0) + p];
        float d = sup_bit(mag[i], peak[s], fl) > 0.0f ? FS(FD(a, mean[s]), 1.0f) : 0.0f;
        k = FA(1.0f, FM(theta, d));
    } else {
        k = full[i];
    }
    ratio[i] = signal_ratio(k, mode, alpha, sin_a, e1, norm);
}
