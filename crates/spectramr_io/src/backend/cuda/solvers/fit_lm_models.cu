// The rows of `ft_lm_*`, as `solvers/fit/cpu_lm_models.rs`; the loop is in `fit_lm.cu`.

#define FT_LM 8
#define FT_E 64
#define FT_M 128
#define FT_ALIAS 6
#define FT_TAU 6.283185307179586476925

struct FtR2B0 {
    static const int P = 4, R = 2;
    static const bool NORMALISE = true;
    const double* t;  // e echo times, then the period of f, the aliases' number and their shifts
    unsigned e;

    __device__ unsigned rows() const { return 2 * e; }
    __device__ void data(const float2* y, ULL stride, double* z) const {
        for (unsigned k = 0; k < e; k++) {
            float2 v = y[k * stride];
            z[2 * k] = v.x;
            z[2 * k + 1] = v.y;
        }
    }
    __device__ void amplitude(const double* z, double r2, double f, double* th) const {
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
    }
    __device__ void at_voxel(double) {}
    __device__ bool start(const double* z, double* th) const { return from(z, 0.0, th); }
    __device__ bool from(const double* z, double shift, double* th) const {
        double step = 1.0e300;
        for (unsigned k = 1; k < e; k++) step = min(step, t[k] - t[k - 1]);
        double re = 0.0, im = 0.0;
        for (unsigned k = 1; k < e; k++) {
            if (t[k] - t[k - 1] <= step * 1.001) {
                double ar = z[2 * k - 2], ai = z[2 * k - 1], br = z[2 * k], bi = z[2 * k + 1];
                re += br * ar + bi * ai;
                im += bi * ar - br * ai;
            }
        }
        double f = atan2(im, re) / (FT_TAU * step) + shift;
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
        amplitude(z, r2, f, th);
        for (int j = 0; j < FT_LM; j++)
            if (!isfinite(th[j])) {
                for (int l = 0; l < FT_LM; l++) th[l] = 0.0;
                return false;
            }
        return fitted;
    }
    __device__ void sample(const double* th, unsigned k, double*, double jac[2][FT_LM],
                           double* v) const {
        double te = t[k], a = exp(-th[2] * te), sn, cs;
        sincos(FT_TAU * th[3] * te, &sn, &cs);
        double br = a * cs, bi = a * sn;
        double sr = th[0] * br - th[1] * bi, si = th[0] * bi + th[1] * br;
        jac[0][0] = br;
        jac[0][1] = -bi;
        jac[0][2] = -te * sr;
        jac[0][3] = FT_TAU * te * -si;
        jac[1][0] = bi;
        jac[1][1] = br;
        jac[1][2] = -te * si;
        jac[1][3] = FT_TAU * te * sr;
        v[0] = sr;
        v[1] = si;
    }
    __device__ void bounds(double*) const {}
    __device__ unsigned aliases() const { return (unsigned)t[e + 1]; }
    __device__ void alias(const double* z, unsigned i, double* th) const {
        from(z, t[e + 2 + i], th);
    }
    __device__ bool same(const double* a, const double* b) const {
        double period = t[e], d = a[3] - b[3];
        if (period > 0.0) d -= period * round(d / period);
        return fabs(d) * (t[e - 1] - t[0]) <= 0.1;
    }
    __device__ void canonical(double* th) const {
        double period = t[e];
        if (aliases() == 0 || period <= 0.0) return;
        double f = th[3] - period * round(th[3] / period), sn, cs;
        sincos(FT_TAU * (th[3] - f) * t[0], &sn, &cs);
        double cr = th[0] * cs - th[1] * sn, ci = th[0] * sn + th[1] * cs;
        th[0] = cr;
        th[1] = ci;
        th[3] = f;
    }
    __device__ void maps(const double* th, double scale, double* out) const {
        out[0] = th[2];
        out[1] = 1e3 * th[3];
        out[2] = scale * hypot(th[0], th[1]);
        out[3] = atan2(th[1], th[0]);
    }
    __device__ void variances(const double* th, const double cov[FT_LM][FT_P], double scale,
                              double* var) const {
        double size = hypot(th[0], th[1]), u = th[0] / size, v = th[1] / size;
        var[0] = cov[2][2];
        var[1] = 1e6 * cov[3][3];
        var[2] = scale * scale * (u * u * cov[0][0] + 2.0 * u * v * cov[1][0] + v * v * cov[1][1]);
        var[3] = (v * v * cov[0][0] - 2.0 * v * u * cov[1][0] + u * u * cov[1][1]) / (size * size);
    }
};

struct FtVfa {
    static const int P = 2, R = 1;
    static const bool NORMALISE = true;
    double tr;
    const double* angles;
    unsigned e;
    // The transmit ratio of the voxel, and the sine and cosine of each angle it gives.
    double b1, sn[FT_E], cs[FT_E];

    __device__ void at_voxel(double ratio) {
        b1 = ratio;
        for (unsigned k = 0; k < e; k++) sincos(b1 * angles[k], &sn[k], &cs[k]);
    }

    __device__ unsigned rows() const { return e; }
    __device__ void data(const float2* y, ULL stride, double* z) const {
        for (unsigned k = 0; k < e; k++) {
            float2 v = y[k * stride];
            z[k] = hypot((double)v.x, (double)v.y);
        }
    }
    __device__ void bounds(double* lo) const {
        double least = 1.0e300;
        for (unsigned k = 0; k < e; k++) least = min(least, angles[k]);
        lo[1] = max(lo[1], 0.5 * log(max(cos(b1 * least), 1e-300)) / tr);
    }
    __device__ unsigned aliases() const { return 0; }
    __device__ void alias(const double*, unsigned, double*) const {}
    __device__ bool same(const double*, const double*) const { return true; }
    __device__ void canonical(double*) const {}
    __device__ bool start(const double* z, double* th) const {
        double n[5] = {};
        for (unsigned k = 0; k < e; k++) {
            double x = z[k] * cs[k] / sn[k], y = z[k] / sn[k];
            n[0] += 1.0;
            n[1] += x;
            n[2] += x * x;
            n[3] += y;
            n[4] += x * y;
        }
        double det = n[0] * n[2] - n[1] * n[1];
        double e1 = (n[0] * n[4] - n[1] * n[3]) / det;
        double amplitude = (n[3] - e1 * n[1]) / n[0];
        bool good = det > 1e-12 * n[0] * n[2] && e1 > 0.0 && amplitude > 0.0;
        for (int j = 0; j < FT_LM; j++) th[j] = 0.0;
        if (good) {
            th[0] = amplitude;
            th[1] = -log(e1) / tr;
        } else {
            th[1] = 1e-3;
            double at[FT_LM] = {1.0, 1e-3, 0.0, 0.0}, jac[2][FT_LM], v[2];
            double top = 0.0, bottom = 0.0;
            for (unsigned k = 0; k < e; k++) {
                sample(at, k, nullptr, jac, v);
                double unit = v[0];
                top += unit * z[k];
                bottom += unit * unit;
            }
            th[0] = bottom > 0.0 ? top / bottom : 1.0;
        }
        return good;
    }
    __device__ void sample(const double* th, unsigned k, double*, double jac[2][FT_LM],
                           double* v) const {
        double e1 = exp(-tr * th[1]);
        double below = 1.0 - e1 * cs[k];
        double unit = sn[k] / below, value = th[0] * unit;
        jac[0][0] = unit;
        jac[0][1] = -tr * e1 * value * cs[k] / below;
        jac[0][2] = jac[0][3] = 0.0;
        v[0] = value;
    }
    __device__ void maps(const double* th, double scale, double* out) const {
        bool decays = th[1] > 0.0;
        double inf = 1.0 / 0.0;
        out[0] = decays ? 1.0 / th[1] : inf;
        out[1] = decays ? scale * th[0] / -expm1(-tr * th[1]) : inf;
        out[2] = th[1];
    }
    __device__ void variances(const double* th, const double cov[FT_LM][FT_P], double scale,
                              double* var) const {
        double below = -expm1(-tr * th[1]), da = 1.0 / below;
        double dr = -th[0] * tr * exp(-tr * th[1]) / (below * below);
        double m0 = da * da * cov[0][0] + 2.0 * da * dr * cov[1][0] + dr * dr * cov[1][1];
        double r1 = th[1], inf = 1.0 / 0.0;
        var[0] = r1 > 0.0 ? cov[1][1] / (r1 * r1 * r1 * r1) : inf;
        var[1] = r1 > 0.0 ? scale * scale * m0 : inf;
        var[2] = cov[1][1];
    }
};
