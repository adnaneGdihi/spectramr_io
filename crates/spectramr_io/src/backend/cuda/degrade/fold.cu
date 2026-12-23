// D56 fov_foldover on device batches (cuda/fold.rs) in the input's dtype (`real`: float32): the
// per-sample support from float64 line sums of |x|, the PE axis zero-padded to 3H and filtered by
// the replica gain on transposed planes ([p][x][y3], so cuFFT sees contiguous columns), cropped
// and windowed back. |x| of a complex value is the correctly rounded hypot (cs.cu `hypot_cr`).

__device__ __forceinline__ float2 fd_load(const void* x, u64 i, u32 real) {
    if (real) return make_float2(((const float*)x)[i], 0.0f);
    return ((const float2*)x)[i];
}

// prof[s h + y] = sum over coils, then columns, of |x| in float64, in the host's order. One block
// per line: its threads take |x| of a run of columns together, thread 0 adds them in order.
extern "C" __global__ void fd_prof(const void* x, double* prof, u32 nb, u32 c, u32 h, u32 w,
                                   u32 real) {
    __shared__ float mag[256];
    u32 t = blockIdx.x;
    if (t >= nb * h) return;
    u32 s = t / h, y = t % h;
    double acc = 0.0;
    for (u32 k = 0; k < c; ++k) {
        u64 base = (((u64)s * c + k) * h + y) * w;
        for (u32 at = 0; at < w; at += blockDim.x) {
            u32 m = min(w - at, blockDim.x);
            if (threadIdx.x < m) {
                float2 v = fd_load(x, base + at + threadIdx.x, real);
                mag[threadIdx.x] = real ? fabsf(v.x) : hypot_cr(v.x, v.y);
            }
            __syncthreads();
            if (threadIdx.x == 0)
                for (u32 j = 0; j < m; ++j) acc += (double)mag[j];
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) prof[t] = acc;
}

// sup[3 s ..] = (centre, fov, fov / 2) of sample s: lines over 0.1 of the NaN-dominant peak.
extern "C" __global__ void fd_sup(const double* prof, float* sup, u32 nb, u32 h, float shrink) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nb) return;
    const double* p = prof + (u64)s * h;
    double top = -RT_INF_D;
    for (u32 y = 0; y < h; ++y) top = (isnan(p[y]) || isnan(top)) ? RT_NAN_D : fmax(top, p[y]);
    long long first = h, last = 0;
    bool any = false;
    for (u32 y = 0; y < h; ++y) {
        if (p[y] > 0.1 * top) {
            if (!any) first = y;
            last = y;
            any = true;
        }
    }
    long long e = last - first + 1;
    float ext = (float)(e < 1 ? 1 : e);
    float fov = __fmul_rn(ext, shrink);
    sup[3 * s] = (float)(first + last) / 2.0f;
    sup[3 * s + 1] = fov;
    sup[3 * s + 2] = fov / 2.0f;
}

// t[p][x][y3] = x[p][y3 - h][x] for y3 in [h, 2h), else 0.
extern "C" __global__ void fd_pad(const void* x, float2* t, u32 h, u32 w, u64 total, u32 real) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 n3 = 3ull * h, pl = n3 * w, p = i / pl;
    u32 r = (u32)(i % pl), xx = r / (3 * h), y3 = r % (3 * h);
    t[i] = (y3 >= h && y3 < 2 * h) ? fd_load(x, (p * h + (y3 - h)) * w + xx, real)
                                    : make_float2(0.0f, 0.0f);
}

// The replica gain 1 + 2 (cos a + cos 2a), a = (2 pi fy) fov[s], on the column FFT t in place,
// times s3 (the pair's scale); f: centred_freqs(3H).
extern "C" __global__ void fd_gain(float2* t, const float* f, const float* sup, u32 c, u32 h,
                                   u32 w, u64 total, float s3) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 n3 = 3ull * h, p = i / (n3 * w);
    u32 ky = ush((u32)(i % n3), 3 * h);
    float a = __fmul_rn(__fmul_rn(6.28318530717958647692f, f[ky]), sup[3 * (p / c) + 1]);
    float g = __fadd_rn(1.0f, __fmul_rn(2.0f, __fadd_rn(__fadd_rn(0.0f, cosf(a)),
                                                        cosf(__fmul_rn(2.0f, a)))));
    t[i] = mul_real(mul_real(t[i], g), s3);
}

// out[p][y][x] = keep(y) t[p][x][y + h], keep 1 on -half <= y - centre < half (mul_real, so a
// non-finite value outside the window stays NaN); a real output takes the real part.
extern "C" __global__ void fd_crop(const float2* t, void* out, const float* sup, u32 c, u32 h,
                                   u32 w, u64 total, u32 real) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, p = i / hw;
    u32 r = (u32)(i % hw), y = r / w, xx = r % w;
    const float* sp = sup + 3 * (p / c);
    float d = __fsub_rn((float)y, sp[0]);
    float keep = (d >= -sp[2] && d < sp[2]) ? 1.0f : 0.0f;
    float2 v = rt_canon(mul_real(t[(p * w + xx) * 3ull * h + h + y], keep));
    if (real) ((float*)out)[i] = v.x;
    else ((float2*)out)[i] = v;
}
