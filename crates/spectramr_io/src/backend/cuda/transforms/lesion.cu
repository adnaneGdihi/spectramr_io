
// ---- SyntheticLesionTransform (transforms/cuda/lesion.rs), one channel per item ----
// Per-block float64 partial sums of each item's voxels, folded in block order (the mean that
// decides the crude tissue's "inside": v > mean).
#define LS_BLK 256
extern "C" __global__ void ls_partial(const float* x, unsigned long long n, double* part) {
    __shared__ double sh[256];
    unsigned item = blockIdx.y;
    const float* v = x + (unsigned long long)item * n;
    double acc = 0.0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x)
        acc = __dadd_rn(acc, (double)v[i]);
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] = __dadd_rn(sh[threadIdx.x], sh[threadIdx.x + off]);
        __syncthreads();
    }
    if (threadIdx.x == 0) part[item * LS_BLK + blockIdx.x] = sh[0];
}
// stats per item: [0] mean (double), then u32 slots via the count and min/max key buffers.
extern "C" __global__ void ls_mean(const double* part, unsigned blocks, unsigned b,
                                   unsigned long long n, double* mean, unsigned* count,
                                   unsigned* lohi) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    double s = 0.0;
    for (unsigned k = 0; k < blocks; ++k) s = __dadd_rn(s, part[i * LS_BLK + k]);
    mean[i] = __ddiv_rn(s, (double)n);
    count[i] = 0;
    lohi[2 * i] = 0xFF800000u;     // min key starts at +Inf
    lohi[2 * i + 1] = 0x007FFFFFu; // max key starts at -Inf
}
__device__ unsigned ls_key(float v) {
    unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ float ls_unkey(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
// Keys of the inside voxels in value order; outside voxels sort last (above every finite key).
extern "C" __global__ void ls_keys(const float* x, unsigned long long n, const double* mean,
                                   unsigned* keys, unsigned* count) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned item = blockIdx.y;
    if (i >= n) return;
    float v = x[(unsigned long long)item * n + i];
    bool in = (double)v > mean[item];
    keys[(unsigned long long)item * n + i] = in ? ls_key(v) : 0xFFFFFFFFu;
    if (in) atomicAdd(count + item, 1u);
}
// The quantile from the selection state: lerp_torch of the two order statistics.
extern "C" __global__ void ls_quantile(const unsigned* state, const float* weight, unsigned b,
                                       float* q) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= b) return;
    const unsigned* st = state + 5 * s;
    float lo = ls_unkey(st[0]), hi = ls_unkey(st[2]), w = weight[s];
    float d = __fsub_rn(hi, lo);
    q[s] = fabsf(w) < 0.5f ? __fmaf_rn(w, d, lo) : __fmaf_rn(__fsub_rn(w, 1.f), d, hi);
}
// kernels/bloch.rs::voxel in its float32 order; e^y through exp_f32 (runtime/powpos.cu), the one
// device exp, rather than CUDA's expf.
__device__ float ls_voxel(unsigned c, float rho, float t1ms, float t2ms, const float* sq) {
    const float eps = 1e-6f;
    float tr = sq[0], te = sq[1], ti = sq[2], alpha = sq[3], bv = sq[4], adc = sq[5];
    float t1 = __fdiv_rn(fmaxf(t1ms, 10.f), 1000.f), t2 = __fdiv_rn(fmaxf(t2ms, 1.f), 1000.f);
    float e1 = exp_f32(__fdiv_rn(-__fdiv_rn(tr, 1000.f), __fadd_rn(t1, eps)));
    float e2 = exp_f32(__fdiv_rn(-__fdiv_rn(te, 1000.f), __fadd_rn(t2, eps)));
    float s;
    if (c == 0) {
        s = __fmul_rn(__fmul_rn(rho, __fsub_rn(1.f, e1)), e2);
    } else if (c == 3) {
        s = __fmul_rn(__fmul_rn(__fmul_rn(rho, __fsub_rn(1.f, e1)), e2), exp_f32(__fmul_rn(-bv, adc)));
    } else if (c == 1) {
        float eti = exp_f32(__fdiv_rn(-__fdiv_rn(ti, 1000.f), __fadd_rn(t1, eps)));
        float in = __fadd_rn(__fsub_rn(1.f, __fmul_rn(2.f, eti)), e1);
        s = __fmul_rn(__fmul_rn(rho, fabsf(in)), e2);
    } else {
        float denom = __fsub_rn(1.f, __fmul_rn(sq[6], e1));
        float gre = fabsf(denom) < 1e-4f
            ? __fmul_rn(__fmul_rn(alpha, __fdiv_rn(__fdiv_rn(tr, 1000.f), __fadd_rn(t1, eps))), e2)
            : __fmul_rn(__fdiv_rn(__fmul_rn(sq[7], __fsub_rn(1.f, e1)), __fadd_rn(denom, 1e-8f)), e2);
        s = __fmul_rn(rho, gre);
    }
    if (isnan(s)) return s;
    return fminf(fmaxf(s, 0.f), 1.f);
}
// Crude tissue (tertiles inside), every lesion's blob in order, the Bloch signal, and the
// item's min/max keys (NaN skipped, as f32::min/max skip it). blobs: per item nl x 5 doubles.
extern "C" __global__ void ls_synth(const float* x, unsigned nx, unsigned ny, unsigned nz,
                                    const double* mean, const unsigned* count, const float* q1,
                                    const float* q2, const double* blobs, unsigned nl,
                                    const float* shifts, unsigned contrast, const float* seq,
                                    float* out, unsigned* lohi) {
    unsigned long long n = (unsigned long long)nx * ny * nz;
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned item = blockIdx.y;
    if (i >= n) return;
    float v = x[(unsigned long long)item * n + i];
    float rho = 0.f, t1 = 1.f, t2 = 1.f;
    if (count[item] > 0 && (double)v > mean[item]) {
        if (v <= q1[item]) { rho = 0.65f; t1 = 832.f; t2 = 79.6f; }
        else if (v <= q2[item]) { rho = 0.78f; t1 = 1331.f; t2 = 110.f; }
        else { rho = 1.f; t1 = 4000.f; t2 = 2000.f; }
    }
    unsigned iz = (unsigned)(i % nz), iy = (unsigned)((i / nz) % ny), ix = (unsigned)(i / ((unsigned long long)ny * nz));
    const double* bl = blobs + (unsigned long long)item * nl * 5;
    for (unsigned k = 0; k < nl; ++k) {
        const double* l = bl + 5 * k;
        double dx = __dsub_rn((double)ix, l[0]), dy = __dsub_rn((double)iy, l[1]), dz = __dsub_rn((double)iz, l[2]);
        double r2 = __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz));
        float blob = __double2float_rn(__dmul_rn(l[4], exp(__ddiv_rn(-r2, l[3]))));
        rho = __fadd_rn(rho, __fmul_rn(blob, shifts[0]));
        t1 = __fadd_rn(t1, __fmul_rn(blob, shifts[1]));
        t2 = __fadd_rn(t2, __fmul_rn(blob, shifts[2]));
    }
    float s = ls_voxel(contrast, rho, t1, t2, seq);
    out[(unsigned long long)item * n + i] = s;
    if (!isnan(s)) {
        atomicMin(lohi + 2 * item, ls_key(s));
        atomicMax(lohi + 2 * item + 1, ls_key(s));
    }
}
// bloch.rs::normalize: min-max unless the range is below 1e-6 (then clamp to [0, 1]).
extern "C" __global__ void ls_norm(float* out, unsigned long long n, const unsigned* lohi) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned item = blockIdx.y;
    if (i >= n) return;
    float lo = ls_unkey(lohi[2 * item]), hi = ls_unkey(lohi[2 * item + 1]);
    float* o = out + (unsigned long long)item * n + i;
    float v = *o, r = __fsub_rn(hi, lo);
    if (r < 1e-6f) {
        *o = isnan(v) ? v : fminf(fmaxf(v, 0.f), 1.f);
    } else {
        *o = __fdiv_rn(__fsub_rn(v, lo), fmaxf(r, 0.01f));
    }
}
