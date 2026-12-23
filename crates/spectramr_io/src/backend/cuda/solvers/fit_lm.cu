// `ft_lm_*`: the rows and the loop of `solvers/fit/cpu_lm*.rs`. The table holds the lower and
// upper bounds, FT_LM each, then the model's constants.

#define FT_LM 4
#define FT_M 128
#define FT_TAU 6.283185307179586476925

struct FtR2B0 {
    static const int P = 4;
    const double* t;
    unsigned e;

    __device__ unsigned rows() const { return 2 * e; }
    __device__ void data(const float2* y, ULL stride, double* z) const {
        for (unsigned k = 0; k < e; k++) {
            float2 v = y[k * stride];
            z[2 * k] = v.x;
            z[2 * k + 1] = v.y;
        }
    }
    __device__ bool start(const double* z, double, double* th) const {
        double step = INFINITY;
        for (unsigned k = 1; k < e; k++) step = min(step, t[k] - t[k - 1]);
        double re = 0.0, im = 0.0;
        for (unsigned k = 1; k < e; k++) {
            if (t[k] - t[k - 1] <= step * 1.001) {
                double ar = z[2 * k - 2], ai = z[2 * k - 1], br = z[2 * k], bi = z[2 * k + 1];
                re += br * ar + bi * ai;
                im += bi * ar - br * ai;
            }
        }
        double f = atan2(im, re) / (FT_TAU * step);
        double r0 = z[0], i0 = z[1], num = 0.0, den = 0.0;
        for (unsigned k = 1; k < e; k++) {
            double r = z[2 * k], i = z[2 * k + 1], gap = t[k] - t[0];
            double x = r * r0 + i * i0, y = i * r0 - r * i0, sn, cs;
            sincos(-FT_TAU * f * gap, &sn, &cs);
            double left = atan2(x * sn + y * cs, x * cs - y * sn);
            double w = (r * r + i * i) * (r0 * r0 + i0 * i0);
            num += w * gap * left;
            den += w * gap * gap;
            if (den > 0.0) {
                f += num / (FT_TAU * den);
                num = 0.0;
            }
        }
        double n[5] = {};
        for (unsigned k = 0; k < e; k++) {
            double r = z[2 * k], i = z[2 * k + 1], w = r * r + i * i, te = t[k];
            if (w > 0.0) {
                double y = 0.5 * log(w);
                n[0] += w;
                n[1] += w * te;
                n[2] += w * te * te;
                n[3] += w * y;
                n[4] += w * y * te;
            }
        }
        double det = n[0] * n[2] - n[1] * n[1];
        bool fitted = det > 1e-12 * n[0] * n[2];
        double r2 = fitted ? (n[1] * n[3] - n[0] * n[4]) / det : 0.0;
        double cr = 0.0, ci = 0.0, power = 0.0;
        for (unsigned k = 0; k < e; k++) {
            double r = z[2 * k], i = z[2 * k + 1], a = exp(-r2 * t[k]), sn, cs;
            sincos(FT_TAU * f * t[k], &sn, &cs);
            cr += a * (r * cs + i * sn);
            ci += a * (i * cs - r * sn);
            power += a * a;
        }
        th[0] = cr / power;
        th[1] = ci / power;
        th[2] = r2;
        th[3] = f;
        for (int j = 0; j < FT_LM; j++)
            if (!isfinite(th[j])) {
                for (int l = 0; l < FT_LM; l++) th[l] = 0.0;
                return false;
            }
        return fitted;
    }
    __device__ double row(const double* th, unsigned m, double, double* jac) const {
        double te = t[m / 2], a = exp(-th[2] * te), sn, cs;
        sincos(FT_TAU * th[3] * te, &sn, &cs);
        double br = a * cs, bi = a * sn;
        double sr = th[0] * br - th[1] * bi, si = th[0] * bi + th[1] * br;
        bool real = m % 2 == 0;
        double value = real ? sr : si, other = real ? -si : sr;
        jac[0] = real ? br : bi;
        jac[1] = real ? -bi : br;
        jac[2] = -te * value;
        jac[3] = FT_TAU * te * other;
        return value;
    }
    __device__ void finish(const double* th, const double cov[FT_LM][FT_P], double scale,
                           double* maps, double* var) const {
        double size = hypot(th[0], th[1]), u = th[0] / size, v = th[1] / size;
        maps[0] = th[2];
        maps[1] = 1e3 * th[3];
        maps[2] = scale * size;
        maps[3] = atan2(th[1], th[0]);
        var[0] = cov[2][2];
        var[1] = 1e6 * cov[3][3];
        var[2] = scale * scale * (u * u * cov[0][0] + 2.0 * u * v * cov[1][0] + v * v * cov[1][1]);
        var[3] = (v * v * cov[0][0] - 2.0 * v * u * cov[1][0] + u * u * cov[1][1]) / (size * size);
    }
};

struct FtVfa {
    static const int P = 2;
    double tr;
    const double* angles;
    unsigned e;

    __device__ unsigned rows() const { return e; }
    __device__ void data(const float2* y, ULL stride, double* z) const {
        for (unsigned k = 0; k < e; k++) {
            float2 v = y[k * stride];
            z[k] = hypot((double)v.x, (double)v.y);
        }
    }
    __device__ bool start(const double* z, double b1, double* th) const {
        double n[5] = {};
        for (unsigned k = 0; k < e; k++) {
            double sn, cs;
            sincos(b1 * angles[k], &sn, &cs);
            double x = z[k] * cs / sn, y = z[k] / sn;
            n[0] += 1.0;
            n[1] += x;
            n[2] += x * x;
            n[3] += y;
            n[4] += x * y;
        }
        double det = n[0] * n[2] - n[1] * n[1];
        double e1 = (n[0] * n[4] - n[1] * n[3]) / det;
        double m0 = (n[3] - e1 * n[1]) / n[0] / (1.0 - e1);
        bool good = det > 1e-12 * n[0] * n[2] && e1 > 0.0 && e1 < 1.0 && m0 > 0.0;
        for (int j = 0; j < FT_LM; j++) th[j] = 0.0;
        if (good) {
            th[0] = m0;
            th[1] = -log(e1) / tr;
        } else {
            th[1] = 1e-3;
            double at[FT_LM] = {1.0, 1e-3, 0.0, 0.0}, jac[FT_LM], top = 0.0, bottom = 0.0;
            for (unsigned k = 0; k < e; k++) {
                double unit = row(at, k, b1, jac);
                top += unit * z[k];
                bottom += unit * unit;
            }
            th[0] = bottom > 0.0 ? top / bottom : 1.0;
        }
        return good;
    }
    __device__ double row(const double* th, unsigned m, double b1, double* jac) const {
        double e1 = exp(-tr * th[1]), sn, cs;
        sincos(b1 * angles[m], &sn, &cs);
        double below = 1.0 - e1 * cs;
        double unit = sn * (1.0 - e1) / below;
        double slope = th[0] * sn * (cs - 1.0) / (below * below);
        jac[0] = unit;
        jac[1] = slope * -tr * e1;
        jac[2] = jac[3] = 0.0;
        return th[0] * unit;
    }
    __device__ void finish(const double* th, const double cov[FT_LM][FT_P], double scale,
                           double* maps, double* var) const {
        double r1 = th[1];
        maps[0] = 1.0 / r1;
        maps[1] = scale * th[0];
        var[0] = cov[1][1] / (r1 * r1 * r1 * r1);
        var[1] = scale * scale * cov[0][0];
    }
};

// `||r||^2`, and `J^T J` (lower) and `J^T r` when `a` is given.
template <class M>
__device__ double ft_assemble(const M& model, const double* th, const double* z, double aux,
                              double a[FT_P][FT_P], double* g) {
    unsigned rows = model.rows();
    double rr = 0.0, jac[FT_LM];
    if (a)
        for (int j = 0; j < M::P; j++) {
            g[j] = 0.0;
            for (int k = 0; k <= j; k++) a[j][k] = 0.0;
        }
    for (unsigned m = 0; m < rows; m++) {
        double r = model.row(th, m, aux, jac) - z[m];
        rr += r * r;
        if (a)
            for (int j = 0; j < M::P; j++) {
                g[j] += jac[j] * r;
                for (int k = 0; k <= j; k++) a[j][k] += jac[j] * jac[k];
            }
    }
    return rr;
}

struct FtLm {
    unsigned max_iter, maps;
    double gtol, xtol, limit;
};

template <class M>
__device__ void ft_lm_voxel(const M& model, const FtLm& job, const double* bounds,
                            const float2* y, double aux, float2* o, ULL hw) {
    const int p = M::P;
    const double *lo = bounds, *hi = bounds + FT_LM;
    unsigned maps = job.maps, rows = model.rows();
    for (unsigned q = 0; q < 2 * maps + 2; q++) o[q * hw] = FT_NAN;
    o[(maps + 1) * hw] = make_float2(0.f, 0.f);
    double z[FT_M];
    model.data(y, hw, z);
    double scale = 0.0;
    for (unsigned m = 0; m < rows; m++) {
        double v = fabs(z[m]);
        scale = (v != v || scale > v) ? scale : v;
    }
    if (!(scale > 0.0 && isfinite(scale) && isfinite(aux))) return;
    double zz = 0.0;
    for (unsigned m = 0; m < rows; m++) {
        z[m] /= scale;
        zz += z[m] * z[m];
    }
    double th[FT_LM] = {};
    bool started = model.start(z, aux, th);
    for (int j = 0; j < p; j++) th[j] = min(max(th[j], lo[j]), hi[j]);
    double a[FT_P][FT_P], g[FT_P];
    double rr = ft_assemble(model, th, z, aux, a, g);
    bool converged = job.max_iter == 0 && started;
    double lam = 1e-3, nu = 2.0;
    for (unsigned it = 0; it < job.max_iter; it++) {
        double cosine = 0.0;
        for (int j = 0; j < p; j++) cosine = fmax(cosine, fabs(g[j]) / sqrt(a[j][j] * rr));
        if (rr <= 1e-24 * zz || cosine <= job.gtol) {
            converged = true;
            break;
        }
        double b[FT_P][FT_P], d[FT_P], step[FT_P];
        for (int j = 0; j < p; j++)
            for (int k = 0; k <= j; k++) b[j][k] = a[j][k];
        for (int j = 0; j < p; j++) b[j][j] += lam * a[j][j];
        if (!ft_factor(b, d, p)) {
            lam *= nu;
            nu *= 2.0;
            continue;
        }
        for (int j = 0; j < p; j++) step[j] = -g[j];
        ft_sub(b, d, step, p);
        double trial[FT_LM] = {th[0], th[1], th[2], th[3]};
        for (int j = 0; j < p; j++) trial[j] = min(max(trial[j] + step[j], lo[j]), hi[j]);
        double small = 0.0, size = 0.0, predicted = 0.0;
        for (int j = 0; j < p; j++) {
            double dj = trial[j] - th[j];
            small += a[j][j] * dj * dj;
            size += a[j][j] * th[j] * th[j];
            predicted += dj * (lam * a[j][j] * dj - g[j]);
        }
        if (sqrt(small) <= job.xtol * (sqrt(size) + job.xtol)) {
            converged = true;
            break;
        }
        double next = ft_assemble(model, trial, z, aux, (double(*)[FT_P]) nullptr, nullptr);
        if (next < rr) {
            double rho = predicted > 0.0 ? (rr - next) / predicted : 0.0, c = 2.0 * rho - 1.0;
            lam *= max(1.0 - c * c * c, 1.0 / 3.0);
            nu = 2.0;
            for (int j = 0; j < p; j++) th[j] = trial[j];
            rr = ft_assemble(model, th, z, aux, a, g);
        } else {
            lam *= nu;
            nu *= 2.0;
        }
    }
    bool inside = true;
    for (int j = 0; j < p; j++) inside = inside && th[j] > lo[j] && th[j] < hi[j];
    double d[FT_P];
    if (!ft_factor(a, d, p)) return;
    if (!(converged && inside && rr <= job.limit * zz)) return;
    double dof = max((int)rows - p, 1);
    double cov[FT_LM][FT_P] = {};
    for (int j = 0; j < p; j++) {
        cov[j][j] = rr / dof;
        ft_sub(a, d, cov[j], p);
    }
    double value[FT_LM] = {}, var[FT_LM] = {};
    model.finish(th, cov, scale, value, var);
    for (unsigned k = 0; k < maps; k++) {
        o[k * hw] = make_float2((float)value[k], 0.f);
        o[(maps + 2 + k) * hw] = make_float2((float)var[k], 0.f);
    }
    o[maps * hw] = make_float2((float)(sqrt(rr) * scale), 0.f);
    o[(maps + 1) * hw] = make_float2(1.f, 0.f);
}

#define FT_LM_ARGS                                                                               \
    const float2 *y, const double *table, const float *aux, unsigned long long aux_len,          \
        float2 *out, unsigned e, unsigned long long hw, unsigned maps, unsigned max_iter,        \
        double gtol, double xtol, double limit, unsigned items

// A new model is its struct above and one kernel of these lines.
#define FT_LM_KERNEL(NAME, ...)                                                                  \
    extern "C" __global__ void NAME(FT_LM_ARGS) {                                                \
        ULL px = SV_E;                                                                           \
        if (px >= hw) return;                                                                    \
        FtLm job = {max_iter, maps, gtol, xtol, limit};                                          \
        const double* consts = table + 2 * FT_LM;                                                \
        auto model = __VA_ARGS__;                                                                \
        SV_ITEMS(it, items) {                                                                    \
            double at = aux ? aux[(it * hw) % aux_len + px] : 1.0;                               \
            ft_lm_voxel(model, job, table, y + it * (ULL)e * hw + px, at,                        \
                        out + it * (ULL)(2 * maps + 2) * hw + px, hw);                           \
        }                                                                                        \
    }

FT_LM_KERNEL(ft_lm_r2b0, (FtR2B0{consts, e}))
FT_LM_KERNEL(ft_lm_vfa, (FtVfa{consts[0], consts + 1, e}))
