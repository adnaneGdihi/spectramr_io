// The ASL and Lorentzian rows of `ft_lm_*`, as `solvers/fit/cpu_lm_contrast.rs`.

#define FT_ASL_STARTS 40
#define FT_PLAIN_ROW_NO_AT                                                                       \
    __device__ void bounds(double*) const {}                                                     \
    __device__ unsigned aliases() const { return 0; }                                            \
    __device__ void alias(const double*, unsigned, double*) const {}                             \
    __device__ bool same(const double*, const double*) const { return true; }                    \
    __device__ void canonical(double*) const {}

struct FtBuxton {
    static const int P = 2, R = 1;
    static const bool NORMALISE = false;
    const double* c;  // pasl, tau, t1_blood, t1_tissue, gain, delta_max, the delays
    unsigned e;
    double m0;
    FT_PLAIN_ROW_NO_AT

    __device__ void at_voxel(double value) { m0 = value; }
    __device__ unsigned rows() const { return e; }
    __device__ void data(const float2* y, ULL stride, double* z) const { ft_reals(y, stride, e, z); }
    __device__ void curve(double delta, double d, double* x, double* slope) const {
        bool pasl = c[0] != 0.0;
        double tau = c[1], tb = c[2], ta = c[3], k = c[4] * m0;
        double t = pasl ? d : d + tau;
        *x = *slope = 0.0;
        if (t <= delta) return;
        double after = t - delta - tau;
        if (pasl) {
            double rate = 1.0 / tb - 1.0 / ta;
            bool flat = fabs(rate) < 1e-9;
            double decay = k * exp(-t / tb);
            double value = flat ? t - delta : expm1(rate * (t - delta)) / rate;
            double s = -exp(rate * (t - delta));
            if (after > 0.0) {
                value -= flat ? after : expm1(rate * after) / rate;
                s += exp(rate * after);
            }
            *x = decay * value;
            *slope = decay * s;
        } else {
            double lead = k * ta * exp(-delta / tb);
            if (after < 0.0) {
                double left = exp(-(t - delta) / ta);
                *x = lead * (1.0 - left);
                *slope = lead * (-(1.0 - left) / tb - left / ta);
            } else {
                *x = lead * exp(-after / ta) * (1.0 - exp(-tau / ta));
                *slope = *x * (1.0 / ta - 1.0 / tb);
            }
        }
    }
    __device__ bool start(const double* z, double* th) const {
        double best = 1.0 / 0.0, delta_max = c[5];
        th[0] = 0.01;
        th[1] = 0.5 * delta_max;
        for (int i = 0; i < FT_ASL_STARTS; i++) {
            double delta = delta_max * (i + 0.5) / FT_ASL_STARTS, x, s, xz = 0.0, xx = 0.0;
            for (unsigned k = 0; k < e; k++) {
                curve(delta, c[6 + k], &x, &s);
                xz += x * z[k];
                xx += x * x;
            }
            if (!(xx > 0.0)) continue;
            double f = xz / xx, miss = 0.0;
            for (unsigned k = 0; k < e; k++) {
                curve(delta, c[6 + k], &x, &s);
                double r = z[k] - f * x;
                miss += r * r;
            }
            if (miss < best) {
                best = miss;
                th[0] = f;
                th[1] = delta;
            }
        }
        return isfinite(best);
    }
    __device__ void sample(const double* th, unsigned k, double*, double jac[2][FT_LM],
                           double* v) const {
        double x, s;
        curve(th[1], c[6 + k], &x, &s);
        jac[0][0] = x;
        jac[0][1] = th[0] * s;
        v[0] = th[0] * x;
    }
    __device__ void maps(const double* th, double, double* value) const {
        value[0] = 6000.0 * th[0];
        value[1] = th[1];
    }
    __device__ void variances(const double*, const double cov[FT_LM][FT_P], double,
                              double* var) const {
        var[0] = 36e6 * cov[0][0];
        var[1] = cov[1][1];
    }
};

template <int POOLS>
struct FtLorentz {
    static const int P = 1 + 2 * POOLS, R = 1;
    static const bool NORMALISE = false;
    const double* c;  // centres[3], n0, n, reference indices[e], spectrum indices[e], offsets[e]
    unsigned e;
    FT_PLAIN_ROW_NO_AT

    __device__ void at_voxel(double) {}
    __device__ unsigned n() const { return (unsigned)c[4]; }
    __device__ unsigned rows() const { return n(); }
    __device__ const double* offsets() const { return c + 5 + 2 * e; }
    __device__ void data(const float2* y, ULL stride, double* z) const {
        unsigned n0 = (unsigned)c[3];
        double s0 = 0.0;
        for (unsigned k = 0; k < n0; k++) s0 += y[(ULL)c[5 + k] * stride].x;
        s0 /= n0;
        for (unsigned k = 0; k < n(); k++)
            z[k] = s0 > 0.0 ? (double)y[(ULL)c[5 + e + k] * stride].x / s0 : (double)FT_QNAN;
    }
    __device__ double line(const double* th, int k, double o) const {
        double u = o - th[0] - c[k], w = th[2 + 2 * k];
        return 1.0 / (1.0 + 4.0 * u * u / (w * w));
    }
    __device__ bool start(const double* z, double* th) const {
        const double* off = offsets();
        unsigned at = 0, count = n();
        double low = 1.0 / 0.0;
        for (unsigned k = 0; k < count; k++)
            if (z[k] < low) {
                low = z[k];
                at = k;
            }
        double d = off[at], depth = fmin(fmax(1.0 - low, 0.05), 1.0);
        double half = 1.0 - 0.5 * depth, lo = d, hi = d;
        for (int k = (int)at - 1; k >= 0 && !(z[k] > half); k--) lo = off[k];
        for (unsigned k = at + 1; k < count && !(z[k] > half); k++) hi = off[k];
        double step = (off[count - 1] - off[0]) / count;
        th[0] = d;
        th[1] = depth;
        th[2] = fmax(hi - lo, 2.0 * step);
        for (int k = 1; k < POOLS; k++) {
            double centre = d + c[k];
            unsigned near = 0;
            for (unsigned j = 0; j < count; j++)
                if (fabs(off[j] - centre) < fabs(off[near] - centre)) near = j;
            double left = 1.0 - z[near] - depth * line(th, 0, off[near]);
            th[1 + 2 * k] = fmin(fmax(left, 0.01), 0.5);
            th[2 + 2 * k] = 2.0;
        }
        return true;
    }
    __device__ void sample(const double* th, unsigned k, double*, double jac[2][FT_LM],
                           double* v) const {
        double o = offsets()[k], value = 1.0, centre = 0.0;
        for (int p = 0; p < POOLS; p++) {
            double l = line(th, p, o), a = th[1 + 2 * p], w = th[2 + 2 * p];
            double u = o - th[0] - c[p];
            value -= a * l;
            jac[0][1 + 2 * p] = -l;
            jac[0][2 + 2 * p] = -a * l * l * 8.0 * u * u / (w * w * w);
            centre -= a * l * l * 8.0 * u / (w * w);
        }
        jac[0][0] = centre;
        v[0] = value;
    }
    __device__ void maps(const double* th, double, double* value) const {
        for (int j = 0; j < FT_LM; j++) value[j] = th[j];
    }
    __device__ void variances(const double*, const double cov[FT_LM][FT_P], double,
                              double* var) const {
        for (int j = 0; j < FT_LM; j++) var[j] = cov[j][j];
    }
};
