// fov_foldover's slice profile and the 3-D cs_recon_artifacts loop (cuda/volume/sequence.rs).
// Volumes are row-major [p][D][H][W]; cs_pair and cs_shrink are cs.cu's.

// prof[s d + k] = the row sums part[((s c + j) d + k) h + y] over coils j and rows y.
extern "C" __global__ void vo_prof_z(const double* part, double* prof, u32 nb, u32 c, u32 d, u32 h) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nb * d) return;
    u32 s = t / d, k = t % d;
    double acc = 0.0;
    for (u32 j = 0; j < c; ++j) {
        const double* p = part + (((u64)s * c + j) * d + k) * h;
        for (u32 y = 0; y < h; ++y) acc += p[y];
    }
    prof[t] = acc;
}

// The edge-padded copy of each (d, h, w) volume.
extern "C" __global__ void vo_cs_pad(const float2* x, float2* X, u32 d, u32 h, u32 w, u32 dp,
                                     u32 hp, u32 wp, u64 total) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    u64 per = (u64)dp * hp * wp, p = t / per, r = t % per;
    u32 i = (u32)(r / ((u64)hp * wp)), j = (u32)(r / wp % hp), k = (u32)(r % wp);
    u32 si = i < d ? i : d - 1, sj = j < h ? j : h - 1, sk = k < w ? k : w - 1;
    X[t] = x[((p * d + si) * h + sj) * w + sk];
}

// munc [lines] in FFT order. measure: Y = X = X munc; else the measured lines replace X's.
extern "C" __global__ void vo_cs_dc(float2* X, float2* Y, const float* munc, u32 lines, u32 w,
                                    u32 measure, u64 total) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    float m = munc[(t / w) % lines];
    if (measure) {
        float2 v = mul_real(X[t], m);
        Y[t] = v;
        X[t] = v;
    } else if (m != 0.f) {
        X[t] = Y[t];
    }
}

// The pair along one axis of a 2 x 2 x 2 cell, `step` apart in v.
__device__ __forceinline__ void vo_pairs(float2* v, int step) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e & step) continue;
        float2 a = v[e], b = v[e + step];
        v[e] = cs_pair(a, b, CS_S);
        v[e + step] = cs_pair(a, b, -CS_S);
    }
}

// One Haar level of the leading (bd, bh, bw) block of every volume, src to dst, one thread per
// 2 x 2 x 2 cell: analysis along D, H then W; synthesis W, H then D (kernels/haar.rs).
extern "C" __global__ void vo_haar3(const float2* src, float2* dst, u32 d, u32 h, u32 w, u32 bd,
                                    u32 bh, u32 bw, u32 inverse, u64 cells) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= cells) return;
    u32 cd = bd / 2, ch = bh / 2, cw = bw / 2;
    u64 per = (u64)cd * ch * cw, p = t / per, r = t % per;
    u32 i = (u32)(r / ((u64)ch * cw)), j = (u32)(r / cw % ch), k = (u32)(r % cw);
    u64 base = p * d * h * w;
    u32 ix[8];
    float2 v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        u32 a = e >> 2, b = (e >> 1) & 1, c = e & 1;
        u32 bands = ((i + a * cd) * h + j + b * ch) * w + k + c * cw;
        u32 samples = ((2 * i + a) * h + 2 * j + b) * w + 2 * k + c;
        v[e] = src[base + (inverse ? bands : samples)];
        ix[e] = inverse ? samples : bands;
    }
    vo_pairs(v, inverse ? 1 : 4);
    vo_pairs(v, 2);
    vo_pairs(v, inverse ? 4 : 1);
#pragma unroll
    for (int e = 0; e < 8; ++e) dst[base + ix[e]] = v[e];
}

extern "C" __global__ void vo_block_copy(const float2* src, float2* dst, u32 d, u32 h, u32 w,
                                         u32 bd, u32 bh, u32 bw, u64 total) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    u64 per = (u64)bd * bh * bw, p = t / per, r = t % per;
    u32 i = (u32)(r / ((u64)bh * bw)), j = (u32)(r / bw % bh), k = (u32)(r % bw);
    u64 at = ((p * d + i) * h + j) * w + k;
    dst[at] = src[at];
}

// The soft threshold of every coefficient outside the coarse (d, h, w) >> levels block.
extern "C" __global__ void vo_cs_soft(float2* X, const float* lam, u32 c, u32 d, u32 h, u32 w,
                                      u32 levels, u64 total) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    u64 per = (u64)d * h * w, p = t / per, r = t % per;
    u32 i = (u32)(r / ((u64)h * w)), j = (u32)(r / w % h), k = (u32)(r % w);
    if (i < (d >> levels) && j < (h >> levels) && k < (w >> levels)) return;
    X[t] = cs_shrink(X[t], lam[p / c]);
}

extern "C" __global__ void vo_cs_crop(const float2* X, const u32* bad, float2* out, u32 d, u32 h,
                                      u32 w, u32 dp, u32 hp, u32 wp, u64 total) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    u64 per = (u64)d * h * w, p = t / per, r = t % per;
    u32 i = (u32)(r / ((u64)h * w)), j = (u32)(r / w % h), k = (u32)(r % w);
    float nan = RT_NAN_F;
    out[t] = bad[p] ? make_float2(nan, nan) : X[((p * dp + i) * hp + j) * wp + k];
}
