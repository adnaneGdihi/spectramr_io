// ---- field_contrast (phys/contrast.rs): the Ernst signal planes, their FFT round trip (done by
// cuFFT between these kernels), the ratio, and the support-preserving rescale.

__device__ __forceinline__ float clamp_lo(float v, float lo) { return v < lo ? lo : v; }

// ernst_magnetization(1, T1 r1, T2 r2) of field_contrast.rs `Ernst::mxy`.
__device__ __forceinline__ float ernst_mxy(float t1, float t2, const float* e) {
    float a = clamp_lo(FM(t1, e[0]), 1e-3f), bb = clamp_lo(FM(t2, e[1]), 1e-3f);
    float e1 = exp_f32(FM(FD(1.0f, a), e[4])), e2 = exp_f32(FM(FD(1.0f, bb), e[5]));
    float num = FM(FM(1.0f, e[2]), FS(1.0f, e1));
    float den = clamp_lo(FS(1.0f, FM(e[3], e1)), 1e-8f);
    return FM(FD(num, den), e2);
}

// Both signal planes (target then source, each n = B' C' H W, B' the maps' batch extent) as
// complex (m, 0).
// e: [tgt r1, r2, sin, cos, -tr, -te, src r1, ...].
extern "C" __global__ void fc_mxy(const float* t1, const float* t2, u64 n, const float* e,
                                  float2* z) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * n) return;
    u64 k = i % n;
    z[i] = make_float2(ernst_mxy(t1[k], t2[k], e + (i < n ? 0 : 6)), 0.0f);
}

// ratio = s_tgt / max(s_src, tiny) where T1 > 0 and T2 > 0, else 1; s = |round trip| s_fft.
extern "C" __global__ void fc_ratio(const float2* z, const float* t1, const float* t2, u64 n,
                                    float sf, float* ratio) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 a = z[i], b = z[n + i];
    float st = hypot_cr(FM(a.x, sf), FM(a.y, sf)), ss = hypot_cr(FM(b.x, sf), FM(b.y, sf));
    ratio[i] = (t1[i] > 0.0f && t2[i] > 0.0f) ? FD(st, clamp_lo(ss, 1.17549435e-38f)) : 1.0f;
}

__device__ __forceinline__ float fc_abs(const void* x, u32 real, u64 i) {
    if (real) return fabsf(((const float*)x)[i]);
    float2 z = ((const float2*)x)[i];
    return hypot_cr(z.x, z.y);
}

// y = x ratio (the ratio plane per `per` consecutive (sample, coil) planes), in x's domain.
__device__ __forceinline__ float2 fc_y(const void* x, u32 real, const float* ratio, u64 hw,
                                       u32 per, u32 planes, u64 i) {
    float m = ratio[(i / hw / per % planes) * hw + i % hw];
    if (real) return make_float2(FM(((const float*)x)[i], m), 0.0f);
    return mul_real(((const float2*)x)[i], m);
}

// Per-sample peak |x| bits over its C H W values.
extern "C" __global__ void fc_peak(const void* x, u32 real, u64 per, u64 total, u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) warp_max(peak + i / per, __float_as_uint(fc_abs(x, real, i)));
}

// Fixed-order float64 partials of (sum |x| m, sum |y| m), m = |x| > 0.1 peak; grid (PRB, B).
extern "C" __global__ void fc_sums(const void* x, u32 real, const float* ratio, u64 hw, u32 per,
                                   u32 planes, u64 cnt, const u32* peak, double2* part) {
    __shared__ double2 red[256];
    u32 s = blockIdx.y;
    float cut = FM(0.1f, __uint_as_float(peak[s]));
    double ax = 0.0, ay = 0.0;
    for (u64 q = (u64)blockIdx.x * blockDim.x + threadIdx.x; q < cnt; q += (u64)gridDim.x * blockDim.x) {
        u64 i = (u64)s * cnt + q;
        float a = fc_abs(x, real, i);
        float m = a > cut ? 1.0f : 0.0f;
        float2 y = fc_y(x, real, ratio, hw, per, planes, i);
        float ya = real ? fabsf(y.x) : hypot_cr(y.x, y.y);
        ax = DA(ax, (double)FM(a, m));
        ay = DA(ay, (double)FM(ya, m));
    }
    red[threadIdx.x] = make_double2(ax, ay);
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

// scale[s] = f32(sum_x) / max(f32(sum_y), tiny), partials in block order.
extern "C" __global__ void fc_scale(const double2* part, u32 b, float* scale) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    double ax = 0.0, ay = 0.0;
    for (u32 k = 0; k < PRB; ++k) {
        ax = DA(ax, part[(u64)s * PRB + k].x);
        ay = DA(ay, part[(u64)s * PRB + k].y);
    }
    scale[s] = FD((float)ax, clamp_lo((float)ay, 1.17549435e-38f));
}

// out = (x ratio) scale, in x's domain.
extern "C" __global__ void fc_apply(const void* x, void* out, u32 real, const float* ratio, u64 hw,
                                    u32 per, u32 planes, u64 cnt, u64 total, const float* scale) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float sc = scale[i / cnt];
    float2 y = fc_y(x, real, ratio, hw, per, planes, i);
    if (real) ((float*)out)[i] = rt_canon(FM(y.x, sc));
    else ((float2*)out)[i] = rt_canon(mul_real(y, sc));
}
