// Core-library level and blur ops on device batches (cuda/degrade/core_lv.rs), in the input's
// dtype: cplx selects float2 values. Each value is the host's float32 expression in its order
// (degrade/level.rs, degrade/blur.rs); the module compiles with -fmad=false, so nothing contracts.
// A complex value times a real is mul_real (kernels.cu), the host's product with (r, 0), so a
// non-finite part reaches the other and a zero's sign matches.

// `gamma` (degrade/gamma.rs): sign(x) max(|x|, 1e-6)^g, or z / m m^g with m = max(|z|, 1e-6).
// A finite element's power is pow_pos (runtime/powpos.cu, bitwise the CPU's); an element with a
// non-finite part takes powf, whose special values are C99's as libm's.
__device__ __forceinline__ float cl_floor(float m) { return isnan(m) ? m : (m < 1e-6f ? 1e-6f : m); }

extern "C" __global__ void cl_gamma(const void* x, void* out, u64 total, u32 cplx, float g) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (cplx) {
        float2 v = ((const float2*)x)[i];
        float m = cl_floor(hypot_cr(v.x, v.y));
        float p = isfinite(v.x) && isfinite(v.y) ? pow_pos(m, (double)g) : powf(m, g);
        ((float2*)out)[i] = rt_canon(mul_real(make_float2(__fdiv_rn(v.x, m), __fdiv_rn(v.y, m)), p));
        return;
    }
    float v = ((const float*)x)[i];
    float s = (float)((0.0f < v) - (v < 0.0f)), m = cl_floor(fabsf(v));
    ((float*)out)[i] = rt_canon(__fmul_rn(s, isfinite(v) ? pow_pos(m, (double)g) : powf(m, g)));
}

// `bias_field`: x (1 + t (a X + b Y)), X and Y the host's linspace tables (ax: Y[h], then X[w]).
extern "C" __global__ void cl_bias(const void* x, void* out, const float* ax, u32 h, u32 w,
                                   u64 total, u32 cplx, float t, float a, float b) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u32 p = (u32)(i % ((u64)h * w));
    float f = 1.0f + t * (a * ax[h + p % w] + b * ax[p / w]);
    if (cplx) {
        float2 v = ((const float2*)x)[i];
        ((float2*)out)[i] = rt_canon(mul_real(v, f));
    } else {
        ((float*)out)[i] = rt_canon(((const float*)x)[i] * f);
    }
}

// `contrast` partials: per group of `per` values, RBLK float64 sums of the real (and imaginary)
// parts in a fixed order; grid (RBLK, groups).
extern "C" __global__ void cl_sum(const void* x, double* part, u64 per, u32 cplx) {
    __shared__ double re[256], im[256];
    u32 blk = blockIdx.x, g = blockIdx.y;
    double a = 0.0, c = 0.0;
    for (u64 i = (u64)blk * blockDim.x + threadIdx.x; i < per; i += (u64)RBLK * blockDim.x) {
        u64 k = (u64)g * per + i;
        if (cplx) {
            float2 v = ((const float2*)x)[k];
            a += (double)v.x;
            c += (double)v.y;
        } else {
            a += (double)((const float*)x)[k];
        }
    }
    re[threadIdx.x] = a;
    im[threadIdx.x] = c;
    __syncthreads();
    for (u32 k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) {
            re[threadIdx.x] += re[threadIdx.x + k];
            im[threadIdx.x] += im[threadIdx.x + k];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        part[2 * ((u64)g * RBLK + blk)] = re[0];
        part[2 * ((u64)g * RBLK + blk) + 1] = im[0];
    }
}

// Each group's mean, its float64 partials folded in order and divided once, rounded to float32.
extern "C" __global__ void cl_mean(const double* part, float2* mean, u32 groups, double per) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    double sr = 0.0, si = 0.0;
    for (u32 k = 0; k < RBLK; ++k) {
        sr += part[2 * ((u64)g * RBLK + k)];
        si += part[2 * ((u64)g * RBLK + k) + 1];
    }
    mean[g] = make_float2((float)(sr / per), (float)(si / per));
}

// `contrast`: (x - m) s + m, m the value's group mean.
extern "C" __global__ void cl_contrast(const void* x, void* out, const float2* mean, u64 per,
                                       u64 total, u32 cplx, float s) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float2 m = mean[i / per];
    if (cplx) {
        float2 v = ((const float2*)x)[i];
        float2 d = mul_real(make_float2(v.x - m.x, v.y - m.y), s);
        ((float2*)out)[i] = rt_canon(make_float2(d.x + m.x, d.y + m.y));
    } else {
        float v = ((const float*)x)[i];
        ((float*)out)[i] = rt_canon((v - m.x) * s + m.x);
    }
}

// One `gaussian_blur` pass: scipy's symmetric correlate1d along W (`along_h` 0) or H, mirror
// extension, in float64 in NI_Correlate1D's order (centre tap, then the pairs outward-in), rounded
// once. Values are floats; `comp` 2 filters a complex batch's parts separately. w: r + 1 weights
// from the centre outward.
__device__ __forceinline__ u32 cl_mirror(int i, u32 n) {
    return i < 0 ? (u32)(-i) : (i >= (int)n ? (u32)(2 * ((int)n - 1) - i) : (u32)i);
}

extern "C" __global__ void cl_blur(const float* x, float* out, const double* w, u32 r, u32 h,
                                   u32 wd, u32 comp, u32 along_h, u64 total) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    u64 p = e / comp;
    u32 col = (u32)(p % wd), row = (u32)(p / wd % h);
    u32 n = along_h ? h : wd, at = along_h ? row : col;
    u64 stride = along_h ? (u64)wd * comp : comp;
    const float* line = x + (e - (u64)at * stride);
    double v = (double)line[(u64)at * stride] * w[0];
    for (u32 j = r; j >= 1; --j) {
        double lo = (double)line[(u64)cl_mirror((int)at - (int)j, n) * stride];
        double hi = (double)line[(u64)cl_mirror((int)at + (int)j, n) * stride];
        v += (lo + hi) * w[j];
    }
    out[e] = rt_canon((float)v);
}
