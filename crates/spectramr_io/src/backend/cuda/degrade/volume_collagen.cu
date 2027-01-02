// ---- magic_angle on a volume (volume/field_maps.rs; the host is field_maps/collagen.rs): the
// anatomy support, its running row totals, the patches and the modulation. ----
#define VG_T 1024

// |x| maximised over the coils (a NaN kept) and the sample's peak as float bits.
extern "C" __global__ void vg_mag(const float2* x, u32 c, u64 vol, u64 total, float* mag,
                                  u32* peak) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 b = i / vol, r = i % vol;
    u32 m = 0;
    for (u32 q = 0; q < c; ++q) {
        float2 z = x[(b * c + q) * vol + r];
        u32 v = __float_as_uint(hypot_cr(z.x, z.y)) & 0x7fffffffu;
        m = v > m ? v : m;
    }
    mag[i] = __uint_as_float(m);
    warp_max(peak + b, m);
}

// The support bit of each voxel in place, and the sample's count of them.
extern "C" __global__ void vg_bits(float* mag, const u32* peak, u64 vol, u64 total, u32* cnt) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    bool in = mag[i] > VM(0.05f, vf_top(peak[i / vol], 1e-8f));
    mag[i] = in ? 1.0f : 0.0f;
    warp_count(cnt + i / vol, in);
}

// An empty support is the whole FOV; then times the mask (`per` 1: one volume per sample).
extern "C" __global__ void vg_fill(float* sup, const u32* cnt, const float* mask, u32 per, u64 vol,
                                   u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = cnt[i / vol] == 0 ? 1.0f : sup[i];
    sup[i] = mask ? VM(v, mask[per ? i : i % vol]) : v;
}

// Each row's float64 support weight.
extern "C" __global__ void vg_rows(const float* sup, u32 w, u64 rows, double* tot) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    double s = 0.0;
    for (u32 x = 0; x < w; ++x) s = DA(s, (double)sup[i * w + x]);
    tot[i] = s;
}

// One block per sample: its `n` row weights to running totals in a fixed order, and the patch
// count round(cover share fov / patch) in 1 .. slots.
extern "C" __global__ void vg_scan(double* tot, u64 n, u64 vol, double cover, double fov,
                                   double patch, u32 slots, u32* np) {
    __shared__ double part[VG_T];
    u32 t = threadIdx.x;
    double* v = tot + (u64)blockIdx.x * n;
    u64 ch = (n + VG_T - 1) / VG_T, lo = t * ch, hi = lo + ch < n ? lo + ch : n;
    double a = 0.0;
    for (u64 p = lo; p < hi; ++p) a = DA(a, v[p]);
    part[t] = a;
    __syncthreads();
    if (t == 0) {
        double run = 0.0;
        for (u32 k = 0; k < VG_T; ++k) {
            double q = part[k];
            part[k] = run;
            run = DA(run, q);
        }
        float share = fmaxf(VD((float)run, (float)vol), 1e-3f);
        double m = rint(__ddiv_rn(DM(DM(cover, (double)share), fov), patch));
        np[blockIdx.x] = (u32)fmin(fmax(m, 1.0), (double)slots);
    }
    __syncthreads();
    a = part[t];
    for (u64 p = lo; p < hi; ++p) {
        a = DA(a, v[p]);
        v[p] = a;
    }
}

// Patch slot i of B x slots: the voxel where the running weight passes its uniform (the row, then
// the voxel in it) and its radii, pt = (cz, cy, cx, rz, ry, rx).
extern "C" __global__ void vg_patch(const double* tot, const float* sup, const float* pick,
                                    const float* rad, const u32* np, const float* ax, u32 b,
                                    u32 slots, u32 d, u32 h, u32 w, float* pt) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * slots) return;
    u64 s = i / slots, n = (u64)d * h;
    if (i % slots >= np[s]) return;
    const double* v = tot + s * n;
    double target = DM((double)pick[i], v[n - 1]);
    u64 lo = 0, hi = n;
    while (lo < hi) {
        u64 mid = (lo + hi) / 2;
        if (v[mid] <= target) lo = mid + 1; else hi = mid;
    }
    u64 row = lo < n - 1 ? lo : n - 1;
    double acc = row ? v[row - 1] : 0.0;
    u32 x = 0;
    for (; x < w - 1; ++x) {
        acc = DA(acc, (double)sup[(s * n + row) * w + x]);
        if (acc > target) break;
    }
    float* p = pt + 6 * (u64)i;
    p[0] = ax[row / h];
    p[1] = ax[d + row % h];
    p[2] = ax[d + h + x];
    for (int q = 0; q < 3; ++q) p[3 + q] = rad[3 * (u64)i + q];
}

__device__ __forceinline__ float vg_sq(float q, float c, float r) {
    float e = VD(VS(q, c), r);
    return VM(e, e);
}

// x times 1 + (boost - 1) sup inside a patch; wv = (uz, uy, ux, frequency, phase) per sample.
extern "C" __global__ void vg_modulate(const float2* x, float2* out, const float* sup,
                                       const float* pt, const u32* np, const float* wv,
                                       const float* ax, float minus_te, float base, float span,
                                       float norm, u32 slots, u32 c, u32 d, u32 h, u32 w,
                                       u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    VfAt a = vf_at(i, d, h, w);
    float weight = sup[i], g = 1.0f, z = ax[a.k], y = ax[d + a.j], e = ax[d + h + a.x];
    bool in = false;
    if (weight != 0.0f) {
        const float* p = pt + 6 * a.b * slots;
        for (u32 k = 0; k < np[a.b] && !in; ++k, p += 6) {
            float s = vg_sq(z, p[0], p[3]);
            if (s >= 1.0f) continue;
            s = VA(s, vg_sq(y, p[1], p[4]));
            in = s < 1.0f && VA(s, vg_sq(e, p[2], p[5])) < 1.0f;
        }
    }
    if (in) {
        const float* v = wv + 5 * a.b;
        float sn, cs;
        float arg = VM(v[3], VA(VA(VM(v[0], z), VM(v[1], y)), VM(v[2], e)));
        rt_sincos(VA(arg, v[4]), &sn, &cs);
        rt_sincos(VM(1.57079637f, sn), &sn, &cs);
        float dip = fabsf(VS(VM(3.0f, VM(cs, cs)), 1.0f));
        float t2 = VA(base, VM(span, exp_f32(VM(-3.0f, dip))));
        float boost = VD(exp_f32(VM(VD(1.0f, t2), minus_te)), norm);
        g = VA(1.0f, VM(VS(boost, 1.0f), weight));
    }
    u64 vol = (u64)d * h * w;
    for (u32 q = 0; q < c; ++q) {
        u64 at = (a.b * c + q) * vol + a.r;
        out[at] = vo_scale(x[at], g);
    }
}
