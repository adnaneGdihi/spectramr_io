// Device twins of masks/traj.rs: the radial, spiral and EPI coordinates and the analytic radial
// and spiral densities, bit for bit. Each float32 step is an explicit-rounding intrinsic in the
// host's operation order, sin/cos are rt_sincos (the host's sincos_f32), and a density's sum is
// one row added serially in float64 and scaled by the row count (the host's definition), so no
// ordered global reduction is needed. Needs fconst.cuh and sincos.cu.
typedef unsigned int u32;
typedef unsigned long long u64;

#define TJ_PI __int_as_float(0x40490fdb)
#define TJ_PI_D 3.141592653589793

// linspace_f32 (kernels/math/axis.rs): torch's contracted start + step i, end - step j.
__device__ __forceinline__ float tj_lin(u64 i, u64 n, float a, float b) {
    if (n == 1) return a;
    float step = __fdiv_rn(__fsub_rn(b, a), __ull2float_rn(n - 1));
    return i < n / 2 ? __fmaf_rn(step, __ull2float_rn(i), a)
                     : __fmaf_rn(-step, __ull2float_rn(n - i - 1), b);
}

// SpiralShape::radius.
__device__ __forceinline__ float tj_radius(float v, float tt, float half, float lin, float one_m) {
    if (v < tt) {
        float q = __fdiv_rn(v, tt);
        return __fmul_rn(__fmul_rn(__fmul_rn(q, q), tt), 0.5f);
    }
    return __fadd_rn(__fmul_rn(__fdiv_rn(__fsub_rn(v, tt), one_m), lin), half);
}

// The raw density weight of sample j of a row: |r| (radial) or the arm radius (spiral).
__device__ __forceinline__ float tj_weight(u32 kind, u64 j, u64 per, float tt, float half, float lin,
                                           float one_m) {
    if (kind == 0) return fabsf(tj_lin(j, per, -0.5f, 0.5f));
    return tj_radius(tj_lin(j, per, 0.0f, 1.0f), tt, half, lin, one_m);
}

// masks::traj::normalised: x / (sum + eps) * numel.
__device__ __forceinline__ float tj_norm(float x, float den, float count) {
    return __fmul_rn(__fdiv_rn(x, den), count);
}

// One thread: out = {sum + eps, low}. Radial: low is the smallest positive normalised weight, the
// stand-in of a zero; spiral: the smallest positive radius (1e-6 when none) that replaces a zero
// radius before the sum.
extern "C" __global__ void traj_dcf_scalars(u32 kind, u64 per, u64 reps, float tt, float half,
                                            float lin, float one_m, float* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float low = 1e-6f;
    if (kind == 1) {
        bool any = false;
        float m = 0.0f;
        for (u64 j = 0; j < per; ++j) {
            float x = tj_weight(kind, j, per, tt, half, lin, one_m);
            if (x > 0.0f && (!any || x < m)) { m = x; any = true; }
        }
        if (any) low = m;
    }
    double sum = 0.0;
    for (u64 j = 0; j < per; ++j) {
        float x = tj_weight(kind, j, per, tt, half, lin, one_m);
        if (kind == 1 && x == 0.0f) x = low;
        sum = __dadd_rn(sum, (double)x);
    }
    float total = __double2float_rn(__dmul_rn(sum, __ull2double_rn(reps)));
    float den = __fadd_rn(total, kind == 0 ? 1e-8f : 0.0f);
    if (kind == 0) {
        float count = __ull2float_rn(per * reps);
        bool any = false;
        float m = 0.0f;
        for (u64 j = 0; j < per; ++j) {
            float d = tj_norm(tj_weight(kind, j, per, tt, half, lin, one_m), den, count);
            if (d > 0.0f && (!any || d < m)) { m = d; any = true; }
        }
        low = m;
    }
    out[0] = den;
    out[1] = low;
}

// The density of sample i of kind 0 (radial), 1 (spiral) or 2 (EPI, all ones); sc = traj_dcf_scalars.
extern "C" __global__ void traj_dcf(u32 kind, u64 per, u64 n, float tt, float half, float lin,
                                    float one_m, const float* sc, float* dcf) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (kind == 2) { dcf[i] = 1.0f; return; }
    float den = sc[0], low = sc[1];
    float x = tj_weight(kind, i % per, per, tt, half, lin, one_m);
    float count = __ull2float_rn(n);
    if (kind == 1) {
        dcf[i] = tj_norm(x == 0.0f ? low : x, den, count);
    } else {
        float d = tj_norm(x, den, count);
        dcf[i] = d == 0.0f ? low : d;
    }
}

// Coordinate i of a (lines, per) trajectory. lines: spokes, arms or EPI lines. ga is the radial
// golden step (float32), gstep the spiral's (float64); turns, tt..one_m are the spiral's.
__device__ __forceinline__ void tj_point(u32 kind, u32 golden, u64 per, u64 lines, u64 i, float ga,
                                         double gstep, float turns, float tt, float half, float lin,
                                         float one_m, float* ox, float* oy) {
    u64 s = i / per, j = i % per;
    float two = 2.0f, sn, cs, x, y;
    if (kind == 0) {
        float a = golden ? __fmul_rn(__ull2float_rn(s), ga)
                         : __fdiv_rn(__fmul_rn(__ull2float_rn(s), TJ_PI), __ull2float_rn(lines));
        rt_sincos(a, &sn, &cs);
        float r = tj_lin(j, per, -0.5f, 0.5f);
        x = __fmul_rn(__fmul_rn(__fmul_rn(r, cs), two), TJ_PI);
        y = __fmul_rn(__fmul_rn(__fmul_rn(r, sn), two), TJ_PI);
    } else if (kind == 1) {
        double ad = golden ? __dmul_rn(__ull2double_rn(s), gstep)
                           : __ddiv_rn(__dmul_rn(__dmul_rn(__ull2double_rn(s), 2.0), TJ_PI_D),
                                       __ull2double_rn(lines));
        float t = tj_lin(j, per, 0.0f, 1.0f);
        float th = __fmul_rn(__fmul_rn(__fmul_rn(t, two), TJ_PI), turns);
        rt_sincos(__fadd_rn(th, __double2float_rn(ad)), &sn, &cs);
        float r = tj_radius(t, tt, half, lin, one_m);
        x = __fmul_rn(__fmul_rn(__fmul_rn(r, cs), two), TJ_PI);
        y = __fmul_rn(__fmul_rn(__fmul_rn(r, sn), two), TJ_PI);
    } else {
        float line = tj_lin((s & 1) ? per - 1 - j : j, per, -0.5f, 0.5f);
        x = __fmul_rn(__fmul_rn(line, two), TJ_PI);
        y = __fmul_rn(__fmul_rn(tj_lin(s, lines, -0.5f, 0.5f), two), TJ_PI);
    }
    *ox = x;
    *oy = y;
}

extern "C" __global__ void traj_coords(u32 kind, u32 golden, u64 per, u64 lines, u64 n, float ga,
                                       double gstep, float turns, float tt, float half, float lin,
                                       float one_m, float* kx, float* ky) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    tj_point(kind, golden, per, lines, i, ga, gstep, turns, tt, half, lin, one_m, &kx[i], &ky[i]);
}
