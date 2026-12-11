// ---- magic_angle (phys/magic.rs): the anatomy support, its CDF, the patch centres and the
// modulation. Counts are exact integer atomics; float64 sums run in a fixed order per sample.
#define MG_SLOTS 64
#define MG_T 1024

// The support bit mag > 0.05 peak_abs(floor fl) and the per-sample count of set bits.
extern "C" __global__ void mg_bits(const float* mag, const u32* peak, u32 b, u64 hw, float fl,
                                   float* sup, u32* cnt) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * b) return;
    float v = sup_bit(mag[i], peak[i / hw], fl);
    sup[i] = v;
    if (v > 0.0f) atomicAdd(cnt + i / hw, 1u);
}

// An empty support is the whole FOV, then times the foreground mask (B planes) when given.
extern "C" __global__ void mg_fill(float* sup, const u32* cnt, const float* mask, u32 b, u64 hw) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw * b) return;
    float v = cnt[i / hw] == 0 ? 1.0f : sup[i];
    if (mask) v = FM(v, mask[i]);
    sup[i] = v;
}

// One block of MG_T threads per sample: the float32 CDF of the float64 running sum of
// (v + 1e-12), each thread's contiguous chunk scanned from its exclusive offset (thread totals
// summed in thread order), and the patch count from the support fraction.
extern "C" __global__ void mg_scan(const float* sup, u64 hw, double cf, double area, float* cdf,
                                   u32* npatch) {
    __shared__ double tc[MG_T], tv[MG_T];
    u32 s = blockIdx.x, t = threadIdx.x;
    const float* v = sup + (u64)s * hw;
    float* out = cdf + (u64)s * hw;
    u64 ch = (hw + MG_T - 1) / MG_T, lo = t * ch, hi = lo + ch < hw ? lo + ch : hw;
    double c = 0.0, a = 0.0;
    for (u64 p = lo; p < hi; ++p) {
        c = DA(c, (double)FA(v[p], 1e-12f));
        a = DA(a, (double)v[p]);
    }
    tc[t] = c;
    tv[t] = a;
    __syncthreads();
    if (t == 0) {
        double run = 0.0, sum = 0.0;
        for (u32 k = 0; k < MG_T; ++k) {
            double q = tc[k];
            tc[k] = run;
            run = DA(run, q);
            sum = DA(sum, tv[k]);
        }
        float frac = fmaxf(FD((float)sum, (float)hw), 1e-3f);
        double np = rint(__ddiv_rn(DM(DM(cf, (double)frac), 4.0), area));
        npatch[s] = (u32)fmin(fmax(np, 1.0), (double)MG_SLOTS);
    }
    __syncthreads();
    double acc = tc[t];
    for (u64 p = lo; p < hi; ++p) {
        acc = DA(acc, (double)FA(v[p], 1e-12f));
        out[p] = (float)acc;
    }
}

// Patch k of sample s: its centre (the CDF's partition point of u last) and radii.
// pt[(s 64 + k)] = (cy, cx, ry, rx).
extern "C" __global__ void mg_patch(const float* cdf, const float* uni, const u32* npatch, u32 b,
                                    u32 h, u32 w, float rs, float4* pt) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * MG_SLOTS) return;
    u32 s = i / MG_SLOTS, k = i % MG_SLOTS;
    if (k >= npatch[s]) return;
    u64 n = (u64)h * w;
    const float* c = cdf + (u64)s * n;
    const float* r = uni + (u64)s * (2 + 3 * MG_SLOTS);
    float target = FM(r[2 + k], c[n - 1]);
    u64 lo = 0, hi = n;
    while (lo < hi) {
        u64 mid = (lo + hi) / 2;
        if (c[mid] <= target) lo = mid + 1; else hi = mid;
    }
    u64 idx = lo < n - 1 ? lo : n - 1;
    float dy = (float)(h > 1 ? h - 1 : 1), dx = (float)(w > 1 ? w - 1 : 1);
    float cy = FS(FD(FM(2.0f, (float)(idx / w)), dy), 1.0f);
    float cx = FS(FD(FM(2.0f, (float)(idx % w)), dx), 1.0f);
    float ry = FM(FA(FM(r[2 + MG_SLOTS + k], 0.1f), 0.02f), rs);
    float rx = FM(FA(FM(r[2 + 2 * MG_SLOTS + k], 0.15f), 0.03f), rs);
    pt[i] = make_float4(cy, cx, ry, rx);
}

// The modulation 1 + (boost(x) - 1) inside(y, x) sup per (sample, pixel).
extern "C" __global__ void mg_mod(const float* sup, const float4* pt, const u32* npatch,
                                  const float* uni, const float* ys, const float* xs, u32 b, u32 h,
                                  u32 w, float t2b, float dt2, float te, float base, float* md) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 hw = (u64)h * w;
    if (i >= hw * b) return;
    u32 s = (u32)(i / hw), p = (u32)(i % hw);
    float x = xs[p % w], y = ys[p / w];
    bool inside = false;
    for (u32 k = 0; k < npatch[s] && !inside; ++k) {
        float4 q = pt[s * MG_SLOTS + k];
        float ex = FD(FS(x, q.y), q.w), ey = FD(FS(y, q.x), q.z);
        float dx2 = FM(ex, ex), dy2 = FM(ey, ey);
        inside = dx2 < 1.0f && dy2 < 1.0f && FA(dx2, dy2) < 1.0f;
    }
    const float* r = uni + (u64)s * (2 + 3 * MG_SLOTS);
    const float pi = 3.14159265358979323846f;
    float freq = FA(FM(r[0], 3.0f), 1.0f), phase = FM(FM(r[1], 2.0f), pi);
    float o = FM((float)1.5707963267948966, sinf(FA(FM(FM(freq, pi), x), phase)));
    float cs = cosf(o);
    float dip = fabsf(FS(FM(3.0f, FM(cs, cs)), 1.0f));
    float t2 = FA(t2b, FM(dt2, expf(FM(-3.0f, dip))));
    float boost = FD(expf(FD(-te, t2)), base);
    float mask = FM(inside ? 1.0f : 0.0f, sup[i]);
    md[i] = FA(1.0f, FM(FS(boost, 1.0f), mask));
}
