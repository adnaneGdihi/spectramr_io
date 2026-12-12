// ---- metal_artifact (phys/metal.rs): the per-sample splat map, its per-row target lists, the
// gather. The host's scatter_add_ adds corner by corner, sources in readout order, so each
// target's list keeps that (corner, source) order and the gather is bitwise the host's sum.

__device__ __forceinline__ float metal_sinc(float x) {
    if (x == 0.0f) return 1.0f;
    float p = FM(3.14159265358979323846f, x);
    return FD(sinf(p), p);
}

// Per pixel of each sample: the kept fraction and the four corners' (target column, weight).
// geo: z[b], ys[b][h], xs[b][w]; prm: a2, scale, bw, te, rf, thk.
extern "C" __global__ void mt_map(const float* z, const float* ys, const float* xs, u32 b, u32 h,
                                  u32 w, float a2, float scale, float bw, float te, float rf,
                                  float thk, u32 ge, float* keep, u32* tix, float* twt) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= hw * b) return;
    u32 s = (u32)(i / hw), p = (u32)(i % hw), j = p % w;
    float zz = z[s], y = ys[(u64)s * h + p / w], x = xs[(u64)s * w + j];
    float s2 = FA(FA(FM(zz, zz), FM(y, y)), FM(x, x));
    float r2 = fmaxf(s2, a2);
    float rr = __fsqrt_rn(r2);
    float hz = FD(FM(scale, FS(FD(FM(3.0f, FM(zz, zz)), r2), 1.0f)), FM(FM(rr, rr), rr));
    float kp = s2 >= a2 ? 1.0f : 0.0f;
    if (ge) {
        float r5 = powf(rr, 5.0f);
        float dw = FD(FM(6.0f, zz), r5);
        float g = FM(scale, FA(FS(dw, FD(FM(FM(15.0f, FM(zz, zz)), zz), powf(rr, 7.0f))),
                               FD(FM(3.0f, zz), r5)));
        kp = FM(kp, fabsf(metal_sinc(FM(FM(FM(g, thk), te), 1e-3f))));
    }
    keep[i] = kp;
    float shift = -FD(hz, bw);
    float dz = FD(FD(FM(-thk, hz), rf), thk);
    float top = (float)(w - 1), pos = FA((float)j, shift), zpos = FA(0.0f, dz);
    float xi = floorf(pos), zi = floorf(zpos), xf = FS(pos, xi), zf = FS(zpos, zi);
    for (u32 k = 0; k < 4; ++k) {
        u32 cz = k >> 1, cx = k & 1;
        float wz = cz == 0 ? FS(1.0f, zf) : zf, wx = cx == 0 ? FS(1.0f, xf) : xf;
        float ix = FA(xi, (float)cx), iz = FA(zi, (float)cz);
        bool ok = ix >= 0.0f && ix <= top && iz >= 0.0f && iz <= 0.0f;
        u64 at = ((u64)s * 4 + k) * hw + p;
        tix[at] = (u32)fminf(fmaxf(ix, 0.0f), top);
        twt[at] = ok ? FM(wz, wx) : 0.0f;
    }
}

// Per (sample, row): a counting sort of the row's 4 W taps by target column, stable in (corner,
// source) order. off[(s h + y)][W + 1], list[(s h + y)][4 W] of tap indices k W + j.
extern "C" __global__ void mt_lists(const u32* tix, u32 b, u32 h, u32 w, u32* off, u32* list) {
    u64 row = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= (u64)b * h) return;
    u64 hw = (u64)h * w, s = row / h, y = row % h;
    u32* o = off + row * (w + 1);
    u32* l = list + row * 4 * w;
    for (u32 t = 0; t <= w; ++t) o[t] = 0;
    for (u32 k = 0; k < 4; ++k)
        for (u32 j = 0; j < w; ++j) o[tix[(s * 4 + k) * hw + y * w + j] + 1] += 1;
    for (u32 t = 0; t < w; ++t) o[t + 1] += o[t];
    for (u32 k = 0; k < 4; ++k)
        for (u32 j = 0; j < w; ++j) {
            u32 t = tix[(s * 4 + k) * hw + y * w + j];
            u32 at = o[t]++;
            l[at] = k * w + j;
        }
    for (u32 t = w; t > 0; --t) o[t] = o[t - 1];
    o[0] = 0;
}

// out[b, c, y, t]: the host accumulator of target t, its taps in list order.
extern "C" __global__ void mt_gather(const void* x, void* out, const float* keep, const float* twt,
                                     const u32* off, const u32* list, u32 b, u32 c, u32 h, u32 w,
                                     u32 real) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w, total = (u64)b * c * hw;
    if (i >= total) return;
    u64 plane = i / hw, s = plane / c;
    u32 p = (u32)(i % hw), y = p / w, t = p % w;
    u64 row = s * h + y;
    const u32* o = off + row * (w + 1);
    const u32* l = list + row * 4 * w;
    u64 xrow = plane * hw + (u64)y * w;
    float ar = 0.0f, ai = 0.0f;
    for (u32 e = o[t]; e < o[t + 1]; ++e) {
        u32 kj = l[e], k = kj / w, j = kj % w;
        float kp = keep[s * hw + (u64)y * w + j];
        float wt = twt[(s * 4 + k) * hw + (u64)y * w + j];
        float re, im;
        if (real) {
            re = FM(((const float*)x)[xrow + j], kp);
            im = 0.0f;
        } else {
            float2 v = mul_real(((const float2*)x)[xrow + j], kp);
            re = v.x;
            im = v.y;
        }
        ar = FA(ar, FM(re, wt));
        ai = FA(ai, FM(im, wt));
    }
    if (real) ((float*)out)[i] = rt_canon(ar);
    else ((float2*)out)[i] = rt_canon(make_float2(ar, ai));
}
