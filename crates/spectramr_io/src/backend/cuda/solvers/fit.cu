// The kernels of the voxelwise fits (`fit.rs`); the arithmetic of `solvers/fit/cpu_*.rs`. A
// thread solves one pixel: x strides over the pixels of a plane and y over the items.

#define FT_P 8
#define FT_QNAN __int_as_float(0x7fc00000)
#define FT_NAN make_float2(FT_QNAN, FT_QNAN)

extern "C" __global__ void ft_fill(float2* x, float v, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) x[it * n + e] = make_float2(v, 0.f);
}

// Cholesky of the equilibrated normal matrix (lower part), in place; false on a small pivot.
template <int N>
__device__ bool ft_factor(double n[N][N], double d[N], int p) {
    for (int j = 0; j < p; j++) {
        if (!(n[j][j] > 0.0) || !isfinite(n[j][j])) return false;
        d[j] = 1.0 / sqrt(n[j][j]);
    }
    for (int j = 0; j < p; j++)
        for (int k = 0; k <= j; k++) n[j][k] *= d[j] * d[k];
    for (int j = 0; j < p; j++) {
        for (int k = 0; k <= j; k++) {
            double v = n[j][k];
            for (int l = 0; l < k; l++) v -= n[j][l] * n[k][l];
            if (j == k) {
                if (!(v > 1e-10)) return false;
                n[j][j] = sqrt(v);
            } else {
                n[j][k] = v / n[k][k];
            }
        }
    }
    return true;
}

template <int N>
__device__ void ft_sub(const double n[N][N], const double d[N], double c[N], int p) {
    for (int j = 0; j < p; j++) c[j] *= d[j];
    for (int j = 0; j < p; j++) {
        for (int l = 0; l < j; l++) c[j] -= n[j][l] * c[l];
        c[j] /= n[j][j];
    }
    for (int j = p - 1; j >= 0; j--) {
        for (int l = j + 1; l < p; l++) c[j] -= n[l][j] * c[l];
        c[j] /= n[j][j];
    }
    for (int j = 0; j < p; j++) c[j] *= d[j];
}

struct FtLin {
    const float2* y;  // the pixel's series, echoes `stride` apart
    const double* x;  // the design (e, p)
    ULL stride;
    unsigned e, p, rule, signal;
    double eps_abs, eps_rel, floor, peak;
    bool decay;

    __device__ double abs_at(unsigned k) const {
        float2 v = y[k * stride];
        return hypot((double)v.x, (double)v.y);
    }
    __device__ void z(unsigned k, double eps, double out[2]) const {
        if (rule != 0u) {
            out[0] = log(max(abs_at(k), eps));
            out[1] = 0.0;
        } else {
            out[0] = y[k * stride].x;
            out[1] = y[k * stride].y;
        }
    }
    __device__ double fitted(unsigned k, const double* c) const {
        double s = 0.0;
        for (unsigned j = 0; j < p; j++) s += x[k * p + j] * c[j];
        return s;
    }
    __device__ double weight(unsigned k, const double* fit) const {
        if (decay && abs_at(k) <= eps_abs + eps_rel * peak) return 0.0;
        if (floor > 0.0 && abs_at(k) < 3.0 * floor) return 0.0;
        if (!signal) return 1.0;
        if (!fit) {
            double a = abs_at(k) / peak;
            return a * a;
        }
        return exp(2.0 * fitted(k, fit)) / (peak * peak);
    }
};

extern "C" __global__ void ft_linfit(const float2* y, const double* x, float2* out, unsigned e,
                                     unsigned p, unsigned long long hw, unsigned planes,
                                     unsigned rule, unsigned signal, unsigned reweight,
                                     double eps_abs, double eps_rel, double floor_,
                                     unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    SV_ITEMS(it, items) {
        float2* o = out + it * (ULL)planes * hw + px;
        for (unsigned q = 0; q + 1 < planes; q++) o[q * hw] = FT_NAN;
        o[(planes - 1) * hw] = make_float2(0.f, 0.f);
        FtLin v = {y + it * (ULL)e * hw + px, x, hw, e, p, rule, signal,
                   eps_abs, eps_rel, floor_, 0.0, rule == 1u};
        for (unsigned k = 0; k < e; k++) {
            double a = v.abs_at(k);
            v.peak = (a != a || v.peak > a) ? v.peak : a;
        }
        if (rule != 0u && v.peak <= 0.0) continue;
        double eps = eps_abs + eps_rel * v.peak;
        double c[2][FT_P] = {}, last[FT_P] = {};
        bool ok = true;
        for (unsigned pass = 0; pass <= reweight && ok; pass++) {
            for (unsigned j = 0; j < p; j++) last[j] = c[0][j];
            double n[FT_P][FT_P] = {}, b[2][FT_P] = {};
            unsigned used = 0;
            for (unsigned k = 0; k < e; k++) {
                double w = v.weight(k, pass > 0 ? last : nullptr), zk[2];
                v.z(k, eps, zk);
                used += w > 0.0;
                for (unsigned j = 0; j < p; j++) {
                    for (unsigned l = 0; l <= j; l++) n[j][l] += w * x[k * p + j] * x[k * p + l];
                    b[0][j] += w * x[k * p + j] * zk[0];
                    b[1][j] += w * x[k * p + j] * zk[1];
                }
            }
            double d[FT_P];
            ok = used >= p && ft_factor(n, d, p);
            if (ok) {
                ft_sub(n, d, b[0], p);
                ft_sub(n, d, b[1], p);
                for (unsigned j = 0; j < p; j++) c[0][j] = b[0][j], c[1][j] = b[1][j];
            }
        }
        if (!ok) continue;
        double r2 = 0.0;
        for (unsigned k = 0; k < e; k++) {
            double w = v.weight(k, reweight > 0 ? last : nullptr), zk[2];
            v.z(k, eps, zk);
            double a = zk[0] - v.fitted(k, c[0]), b = zk[1] - v.fitted(k, c[1]);
            r2 += w * (a * a + b * b);
        }
        float residual = (float)(sqrt(r2) * (signal ? v.peak : 1.0));
        if (rule == 0u || rule == 3u) {
            for (unsigned j = 0; j < p; j++)
                o[j * hw] = make_float2((float)c[0][j], (float)c[1][j]);
            o[p * hw] = make_float2(residual, 0.f);
        } else if (rule == 1u) {
            double rate = c[0][1];
            double first = x[1], last_t = x[1];
            for (unsigned k = 1; k < e; k++)
                first = min(first, x[k * p + 1]), last_t = max(last_t, x[k * p + 1]);
            if (!(rate * (last_t - first) > 1e-6)) continue;
            o[0] = make_float2((float)(1.0 / rate), 0.f);
            o[hw] = make_float2((float)rate, 0.f);
            o[2 * hw] = make_float2((float)exp(c[0][0]), 0.f);
            o[3 * hw] = make_float2(residual, 0.f);
        } else {
            o[0] = make_float2((float)c[0][1], 0.f);
            o[hw] = make_float2((float)exp(c[0][0]), 0.f);
            o[2 * hw] = make_float2((float)c[0][0], 0.f);
            o[3 * hw] = make_float2(residual, 0.f);
        }
        bool floored = false;
        for (unsigned k = 0; k < e; k++) floored = floored || v.abs_at(k) <= eps;
        o[(planes - 1) * hw] = make_float2(rule >= 2u && floored ? 0.f : 1.f, 0.f);
    }
}

#define FT_DIR 3

extern "C" __global__ void ft_phase(const float2* y, const double* scale, float2* out, unsigned n,
                                    unsigned coils, unsigned long long hw, unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    SV_ITEMS(it, items) {
        const float2* data = y + it * (ULL)(n + 1) * coils * hw + px;
        float2* o = out + it * (ULL)(n + 3) * hw + px;
        double cr[FT_DIR] = {}, ci[FT_DIR] = {}, power = 0.0;
        for (unsigned c = 0; c < coils; c++) {
            float2 a = data[c * hw];
            double ar = a.x, ai = a.y;
            power += ar * ar + ai * ai;
            for (unsigned d = 0; d < n; d++) {
                float2 b = data[((ULL)(d + 1) * coils + c) * hw];
                double br = b.x, bi = b.y;
                cr[d] += br * ar + bi * ai;
                ci[d] += bi * ar - br * ai;
            }
        }
        bool valid = true;
        for (unsigned d = 0; d < n; d++) valid = valid && (cr[d] != 0.0 || ci[d] != 0.0);
        double speed = 0.0;
        for (unsigned d = 0; d < n; d++) {
            double v = scale[d] * atan2(ci[d], cr[d]);
            speed += v * v;
            o[d * hw] = make_float2(valid ? (float)v : FT_QNAN, 0.f);
        }
        o[n * hw] = make_float2(valid ? 1.f : 0.f, 0.f);
        o[(n + 1) * hw] = make_float2(valid ? (float)sqrt(power) : FT_QNAN, 0.f);
        o[(n + 2) * hw] = make_float2(valid ? (float)sqrt(speed) : FT_QNAN, 0.f);
    }
}
