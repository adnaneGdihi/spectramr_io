// RandomMotionBlur (transforms/project/motion_blur.rs over kernels/conv/dense.rs correlate3):
// each output sums w[i, j, l] x[a + i - r, b + j - r, c + l - r] in float64 over (i, j, l) in
// order, out-of-volume taps skipped, rounded once: the host's order, so the result is bitwise.
// A thread owns ZR consecutive outputs along the last axis; grid row y is the item. w: per item
// k^3 float64 weights; skip[item] != 0 copies the item.
#define ZR 8
extern "C" __global__ void tf_blur(const float* x, float* out, const double* w, const float* skip,
                                   u32 c, u32 nx, u32 ny, u32 nz, u32 k) {
    u64 item = blockIdx.y;
    u64 zt = (nz + ZR - 1) / ZR;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)c * nx * ny * zt) return;
    u32 z0 = (u32)(t % zt) * ZR;
    u64 row = t / zt;
    u32 b = (u32)(row % ny), a = (u32)((row / ny) % nx), ch = (u32)(row / ny / nx);
    u64 vol = (u64)nx * ny * nz;
    const float* src = x + (item * c + ch) * vol;
    float* dst = out + (item * c + ch) * vol + ((u64)a * ny + b) * nz + z0;
    u32 nr = nz - z0 < ZR ? nz - z0 : ZR;
    if (skip[item] != 0.0f) {
        const float* s = src + ((u64)a * ny + b) * nz + z0;
        for (u32 r = 0; r < nr; ++r) dst[r] = s[r];
        return;
    }
    const double* wk = w + item * k * k * k;
    int rk = (int)k / 2;
    double acc[ZR];
    for (u32 r = 0; r < ZR; ++r) acc[r] = 0.0;
    for (u32 i = 0; i < k; ++i) {
        int sa = (int)a + (int)i - rk;
        if (sa < 0 || sa >= (int)nx) continue;
        for (u32 j = 0; j < k; ++j) {
            int sb = (int)b + (int)j - rk;
            if (sb < 0 || sb >= (int)ny) continue;
            const float* line = src + ((u64)sa * ny + sb) * nz;
            const double* wl = wk + (i * k + j) * k;
            for (u32 l = 0; l < k; ++l) {
                double wt = __ldg(wl + l);
#pragma unroll
                for (u32 r = 0; r < ZR; ++r) {
                    int sz = (int)(z0 + r + l) - rk;
                    if (r < nr && sz >= 0 && sz < (int)nz)
                        acc[r] = __dadd_rn(acc[r], __dmul_rn(wt, (double)__ldg(line + sz)));
                }
            }
        }
    }
    for (u32 r = 0; r < nr; ++r) dst[r] = rt_canon((float)acc[r]);
}
