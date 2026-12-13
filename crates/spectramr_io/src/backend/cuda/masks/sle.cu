// The SLE budget mask (masks/sle.rs::sle_budget) on the device, bitwise the host's: one block per
// mask, looping over shots-of-16 batches like budget_mask. Per batch: the stream's float32
// increments and flips, the float64 slit-map recurrence (every step of one trace independent, so
// threads split (trace, step) and sync between the steps j), the float32 raster and the in-order
// dedupe (one thread: it is a sequence). Needs rng.cu, fconst.cuh and hypot64.cu.
#define SLE_BATCH 16
#define SLE_BLOCK 256

// cmath.sqrt on finite input (sle.rs::csqrt); hypot is the correctly rounded one.
__device__ void sle_csqrt(double re, double im, double* sr, double* si) {
    if (re == 0.0 && im == 0.0) { *sr = 0.0; *si = im; return; }
    double ax = fabs(re), ay = fabs(im), s;
    if (ax < 2.2250738585072014e-308 && ay < 2.2250738585072014e-308) {
        ax = __dmul_rn(ax, 9007199254740992.0);
        s = __dmul_rn(__dsqrt_rn(__dadd_rn(ax, hypot64_cr(ax, __dmul_rn(ay, 9007199254740992.0)))),
                      7.450580596923828125e-09);
    } else {
        ax = __ddiv_rn(ax, 8.0);
        s = __dmul_rn(2.0, __dsqrt_rn(__dadd_rn(ax, hypot64_cr(ax, __ddiv_rn(ay, 8.0)))));
    }
    double d = __ddiv_rn(ay, __dmul_rn(2.0, s));
    if (re >= 0.0) { *sr = s; *si = copysign(d, im); }
    else { *sr = d; *si = copysign(s, im); }
}

// raster index of coordinate v on axis c of trace t: unit position, optional mirror, f32 truncation.
__device__ __forceinline__ u32 sle_idx(float v, float lo, float span, bool flip, u32 n) {
    float unit = __fdiv_rn(__fsub_rn(v, lo), span);
    if (flip) unit = __fsub_rn(1.0f, unit);
    long long q = (long long)__fmul_rn(unit, (float)(n - 1));
    return (u32)(q < 0 ? 0 : (q > (long long)n - 1 ? (long long)n - 1 : q));
}

// Per mask b (blockIdx.x): scratch holds, per trace, inc (f32), u, zre, zim (f64) over `steps`
// and lin (u32) over steps + 1. status: 0, 1 n_points over the allowed bins, 2 the shot cap.
extern "C" __global__ void sle_budget(const u64* seeds, const u64* n_points, const u8* allowed,
                                      u32 h, u32 w, u32 steps, u32 max_traces, double kappa,
                                      u8* out, unsigned char* scratch, int* shots, int* status) {
    __shared__ float lo[SLE_BATCH * 2], span[SLE_BATCH * 2];
    __shared__ u32 count, used, done, flips;
    u32 b = blockIdx.x, hw = h * w, pts = steps + 1;
    u64 seed = seeds[b], want = n_points[b];
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    const u8* al = allowed ? allowed + (u64)b * hw : 0;
    u8* mask = out + (u64)b * hw;
    u64 per = (u64)SLE_BATCH * (steps * (4 + 8 + 8 + 8) + pts * 4);
    unsigned char* base = scratch + (u64)b * per;
    float* inc = (float*)base;
    double* uu = (double*)(inc + SLE_BATCH * steps);
    double* zre = uu + SLE_BATCH * steps;
    double* zim = zre + SLE_BATCH * steps;
    u32* lin = (u32*)(zim + SLE_BATCH * steps);
    double dt = __ddiv_rn(1.0, (double)steps);
    double eps = __dmul_rn(2.0, __dsqrt_rn(dt)), scale = __dsqrt_rn(__dmul_rn(kappa, dt));
    double ee = __dmul_rn(eps, eps);
    if (threadIdx.x == 0) {
        u64 free = 0;
        for (u32 i = 0; i < hw; ++i) { mask[i] = 0; free += !al || al[i]; }
        count = 0; used = 0; done = 0;
        status[b] = want > free ? 1 : 0;
        shots[b] = 0;
        if (want > free) done = 1;
    }
    __syncthreads();
    for (u32 batch = 0; !done && count < want; ++batch) {
        __syncthreads();  // every thread has read done and count
        if (threadIdx.x == 0 && used >= max_traces) { status[b] = 2; done = 1; }
        __syncthreads();
        if (done) break;
        for (u32 e = threadIdx.x; e < SLE_BATCH * steps; e += blockDim.x)
            inc[e] = normal_f32(k0, k1, ((2ull * batch) << 32) + e);
        __syncthreads();
        if (threadIdx.x < SLE_BATCH) {  // the cumulative sum is a sequence per trace
            u32 t = threadIdx.x;
            double acc = 0.0;
            for (u32 s = 0; s < steps; ++s) {
                acc = __dadd_rn(acc, (double)inc[t * steps + s]);
                double d = __dmul_rn(scale, acc);
                uu[t * steps + s] = d;
                zre[t * steps + s] = d;
                zim[t * steps + s] = eps;
            }
        }
        if (threadIdx.x == 0) {
            flips = 0;
            for (u32 k = 0; k < 2 * SLE_BATCH; ++k)
                if (uniform_f32(k0, k1, (((2ull * batch) + 1) << 32) + k) < 0.5f) flips |= 1u << k;
        }
        __syncthreads();
        for (int j = (int)steps - 2; j >= 0; --j) {
            u32 m = steps - 1 - j;  // steps j + 1 .. steps - 1 of every trace
            for (u32 e = threadIdx.x; e < SLE_BATCH * m; e += blockDim.x) {
                u32 t = e / m, v = j + 1 + e % m;
                double uj = uu[t * steps + j], vr = zre[t * steps + v], vi = zim[t * steps + v];
                double a = __dsub_rn(vr, uj), bb = __dsub_rn(vi, 0.0);
                double wr, wi;
                sle_csqrt(__dsub_rn(__dsub_rn(__dmul_rn(a, a), __dmul_rn(bb, bb)), ee),
                          __dsub_rn(__dadd_rn(__dmul_rn(a, bb), __dmul_rn(bb, a)), 0.0), &wr, &wi);
                if (wi < 0.0) { wr = -wr; wi = -wi; }
                zre[t * steps + v] = __dadd_rn(uj, wr);
                zim[t * steps + v] = __dadd_rn(0.0, wi);
            }
            __syncthreads();
        }
        if (threadIdx.x < SLE_BATCH) {  // per-trace bounds over the origin and the tips
            u32 t = threadIdx.x;
            float l0 = 0.0f, l1 = 0.0f, h0 = 0.0f, h1 = 0.0f;
            for (u32 s = 0; s < steps; ++s) {
                float x = __double2float_rn(zre[t * steps + s]), y = __double2float_rn(zim[t * steps + s]);
                l0 = fminf(l0, x); h0 = fmaxf(h0, x); l1 = fminf(l1, y); h1 = fmaxf(h1, y);
            }
            lo[2 * t] = l0; lo[2 * t + 1] = l1;
            span[2 * t] = fmaxf(__fsub_rn(h0, l0), 1e-6f);
            span[2 * t + 1] = fmaxf(__fsub_rn(h1, l1), 1e-6f);
        }
        __syncthreads();
        for (u32 e = threadIdx.x; e < SLE_BATCH * pts; e += blockDim.x) {
            u32 t = e / pts, k = e % pts;
            float x = 0.0f, y = 0.0f;
            if (k > 0) {
                x = __double2float_rn(zre[t * steps + k - 1]);
                y = __double2float_rn(zim[t * steps + k - 1]);
            }
            u32 col = sle_idx(x, lo[2 * t], span[2 * t], (flips >> (2 * t)) & 1, w);
            u32 row = sle_idx(y, lo[2 * t + 1], span[2 * t + 1], (flips >> (2 * t + 1)) & 1, h);
            lin[e] = row * w + col;
        }
        __syncthreads();
        if (threadIdx.x == 0) {  // first-come dedupe over the shots in order
            u32 last = 0xffffffffu;
            for (u32 k = 0; k < SLE_BATCH * pts && count < want; ++k) {
                u32 bin = lin[k];
                if ((!al || al[bin]) && mask[bin] == 0) { mask[bin] = 1; ++count; last = k / pts; }
            }
            used += (last != 0xffffffffu && count >= want) ? last + 1 : SLE_BATCH;
            shots[b] = (int)used;
        }
        __syncthreads();
    }
}
