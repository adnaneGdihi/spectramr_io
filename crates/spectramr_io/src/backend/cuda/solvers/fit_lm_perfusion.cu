// The diffusion and perfusion rows of `ft_lm_*`, as `solvers/fit/cpu_lm_perfusion.rs`.

#define FT_GRID 48  // IVIM_GRID
#define FT_GOLDEN 24

// No aliases, no bounds of its own, no constants per voxel.
#define FT_PLAIN_ROW                                                                             \
    __device__ void at_voxel(double) {}                                                          \
    __device__ void bounds(double*) const {}                                                     \
    __device__ unsigned aliases() const { return 0; }                                            \
    __device__ void alias(const double*, unsigned, double*) const {}                             \
    __device__ bool same(const double*, const double*) const { return true; }                    \
    __device__ void canonical(double*) const {}                                                  \
    __device__ unsigned rows() const { return e; }

__device__ void ft_reals(const float2* y, ULL stride, unsigned e, double* z) {
    for (unsigned k = 0; k < e; k++) z[k] = y[k * stride].x;
}

struct FtIvim {
    static const int P = 4, R = 1;
    static const bool NORMALISE = true;
    double split, star_lo, star_hi;
    const double* b;  // e values, then FT_GRID rows of exp(-b d_star)
    unsigned e;
    FT_PLAIN_ROW

    __device__ void data(const float2* y, ULL stride, double* z) const {
        for (unsigned k = 0; k < e; k++) {
            float2 v = y[k * stride];
            z[k] = hypot((double)v.x, (double)v.y);
        }
    }
    // `v = exp(-b d)` and its sums are fixed in the search; `u` is `exp(-b d_star)`, from the
    // grid or computed here.
    __device__ double amplitudes(const double* z, const double* v, double vv, double vs, double ss,
                                 const double* u, double d_star, double* p, double* q) const {
        double uu = 0.0, uv = 0.0, us = 0.0;
        for (unsigned k = 0; k < e; k++) {
            double uk = u ? u[k] : exp(-b[k] * d_star);
            uu += uk * uk;
            uv += uk * v[k];
            us += uk * z[k];
        }
        double det = uu * vv - uv * uv;
        if (det <= 1e-12 * uu * vv) {
            *p = *q = 0.0;
            return 1.0 / 0.0;
        }
        *p = (vv * us - uv * vs) / det;
        *q = (uu * vs - uv * us) / det;
        return ss - *p * us - *q * vs;
    }
    __device__ bool start(const double* z, double* th) const {
        double n[5] = {};
        for (unsigned k = 0; k < e; k++) {
            double s = z[k];
            if (b[k] >= split && s > 0.0) {
                double w = s * s, y = log(s);
                n[0] += w;
                n[1] += w * b[k];
                n[2] += w * b[k] * b[k];
                n[3] += w * y;
                n[4] += w * y * b[k];
            }
        }
        double det = n[0] * n[2] - n[1] * n[1];
        bool fitted = det > 1e-12 * n[0] * n[2];
        double d = fitted ? fmax((n[1] * n[3] - n[0] * n[4]) / det, 0.0) : 1e-3;
        double lo = log(star_lo), hi = log(star_hi), step = (hi - lo) / (FT_GRID - 1);
        double best = 1.0 / 0.0, at = lo, p, q;
        double v[FT_E], vv = 0.0, vs = 0.0, ss = 0.0;
        for (unsigned k = 0; k < e; k++) {
            v[k] = exp(-b[k] * d);
            vv += v[k] * v[k];
            vs += v[k] * z[k];
            ss += z[k] * z[k];
        }
        for (int i = 0; i < FT_GRID; i++) {
            const double* row = b + e * (1 + i);
            double x = lo + step * i, c = amplitudes(z, v, vv, vs, ss, row, 0.0, &p, &q);
            if (c < best) {
                best = c;
                at = x;
            }
        }
        const double ratio = 0.6180339887498949;
        double left = fmax(at - step, lo), right = fmin(at + step, hi);
        for (int i = 0; i < FT_GOLDEN; i++) {
            double x1 = right - ratio * (right - left), x2 = left + ratio * (right - left);
            if (amplitudes(z, v, vv, vs, ss, nullptr, exp(x1), &p, &q) <
                amplitudes(z, v, vv, vs, ss, nullptr, exp(x2), &p, &q))
                right = x2;
            else
                left = x1;
        }
        double d_star = exp(0.5 * (left + right));
        amplitudes(z, v, vv, vs, ss, nullptr, d_star, &p, &q);
        bool good = fitted && p + q > 0.0;
        th[0] = good ? p + q : 1.0;
        th[1] = good ? p / (p + q) : 0.1;
        th[2] = d;
        th[3] = d_star;
        return good;
    }
    __device__ void sample(const double* th, unsigned k, double*, double jac[2][FT_LM],
                           double* v) const {
        double u = exp(-b[k] * th[3]), w = exp(-b[k] * th[2]);
        double unit = th[1] * u + (1.0 - th[1]) * w;
        jac[0][0] = unit;
        jac[0][1] = th[0] * (u - w);
        jac[0][2] = -b[k] * th[0] * (1.0 - th[1]) * w;
        jac[0][3] = -b[k] * th[0] * th[1] * u;
        v[0] = th[0] * unit;
    }
    __device__ void maps(const double* th, double scale, double* out) const {
        out[0] = th[1];
        out[1] = th[2];
        out[2] = th[3];
        out[3] = scale * th[0];
    }
    __device__ void variances(const double*, const double cov[FT_LM][FT_P], double scale,
                              double* var) const {
        var[0] = cov[1][1];
        var[1] = cov[2][2];
        var[2] = cov[3][3];
        var[3] = scale * scale * cov[0][0];
    }
};

template <bool VP>
struct FtTofts {
    static const int P = VP ? 3 : 2, R = 1;
    static const bool NORMALISE = false;
    double dt;
    const double* cp;
    unsigned e;
    FT_PLAIN_ROW

    __device__ void data(const float2* y, ULL stride, double* z) const {
        ft_reals(y, stride, e, z);
    }
    __device__ bool start(const double* z, double* th) const {
        const int p = P;
        double n[FT_P][FT_P] = {}, rhs[FT_P] = {}, d[FT_P], icp = 0.0, ic = 0.0;
        for (unsigned k = 0; k < e; k++) {
            if (k > 0) {
                icp += 0.5 * dt * (cp[k] + cp[k - 1]);
                ic += 0.5 * dt * (z[k] + z[k - 1]);
            }
            double x[3] = {icp, -ic, cp[k]};
            for (int j = 0; j < p; j++) {
                for (int l = 0; l <= j; l++) n[j][l] += x[j] * x[l];
                rhs[j] += x[j] * z[k];
            }
        }
        th[0] = 0.002;
        th[1] = 0.2;
        th[2] = VP ? 0.05 : 0.0;
        th[3] = 0.0;
        if (!ft_factor(n, d, p)) return false;
        ft_sub(n, d, rhs, p);
        double kep = rhs[1], vp = VP ? rhs[2] : 0.0, ktrans = rhs[0] - kep * vp;
        if (!(kep > 0.0 && isfinite(ktrans) && isfinite(vp))) return false;
        th[0] = ktrans;
        th[1] = ktrans / kep;
        th[2] = vp;
        return true;
    }
    __device__ void sample(const double* th, unsigned k, double* carry, double jac[2][FT_LM],
                           double* v) const {
        double ktrans = th[0], ve = th[1], vp = VP ? th[2] : 0.0;
        double kep = ktrans / ve, q = exp(-kep * dt), c = cp[k];
        carry[1] = q * (carry[1] - dt * carry[0]);
        carry[0] = q * carry[0] + c;
        double t = dt * k, first = cp[0] * exp(-kep * t);
        double conv = dt * (carry[0] - 0.5 * first - 0.5 * c);
        double slope = dt * (carry[1] + 0.5 * t * first);
        jac[0][0] = conv + kep * slope;
        jac[0][1] = -kep * kep * slope;
        jac[0][2] = VP ? c : 0.0;
        jac[0][3] = 0.0;
        v[0] = ktrans * conv + vp * c;
    }
    __device__ void maps(const double* th, double, double* out) const {
        out[0] = th[0];
        out[1] = th[1];
        out[2] = VP ? th[2] : 0.0;
        out[3] = th[0] / th[1];
    }
    __device__ void variances(const double* th, const double cov[FT_LM][FT_P], double,
                              double* var) const {
        double a = 1.0 / th[1], b = -th[0] / (th[1] * th[1]);
        var[0] = cov[0][0];
        var[1] = cov[1][1];
        var[2] = VP ? cov[2][2] : 0.0;
        var[3] = a * a * cov[0][0] + 2.0 * a * b * cov[1][0] + b * b * cov[1][1];
    }
};

#define FT_STARTS (FT_ALIAS + 1)

struct FtGamma {
    static const int P = 4, R = 1;
    static const bool NORMALISE = true;
    const double* t;  // e frame times, then rows of t0, alpha, beta, norm and the unit curve
    unsigned e, atoms;
    // The starts after the best one.
    double others[FT_STARTS - 1][FT_LM];

    __device__ void at_voxel(double) {}
    __device__ void bounds(double*) const {}
    __device__ bool same(const double*, const double*) const { return true; }
    __device__ void canonical(double*) const {}
    __device__ unsigned rows() const { return e; }
    __device__ unsigned aliases() const { return FT_STARTS - 1; }
    __device__ void alias(const double*, unsigned i, double* th) const {
        for (int j = 0; j < FT_LM; j++) th[j] = others[i][j];
    }
    __device__ void data(const float2* y, ULL stride, double* z) const {
        ft_reals(y, stride, e, z);
    }
    __device__ bool start(const double* z, double* th) {
        double dt = (t[e - 1] - t[0]) / (e - 1), score[FT_STARTS] = {};
        unsigned at[FT_STARTS] = {};
        const double* table = t + e;
        for (unsigned i = 0; i < atoms; i++) {
            const double* atom = table + (ULL)i * (4 + e);
            double sum[8] = {};
            unsigned k = 0;
            for (; k + 8 <= e; k += 8)
                for (int l = 0; l < 8; l++) sum[l] += atom[4 + k + l] * z[k + l];
            double tail = 0.0, s = 0.0;
            for (; k < e; k++) tail += atom[4 + k] * z[k];
            for (int l = 0; l < 8; l++) s += sum[l];
            s += tail;
            int low = 0;
            for (int j = 1; j < FT_STARTS; j++)
                if (score[j] < score[low]) low = j;
            if (!(s > score[low])) continue;
            int slot = low;
            for (int j = 0; j < FT_STARTS; j++) {
                const double* other = table + (ULL)at[j] * (4 + e);
                if (score[j] > 0.0 && fabs(atom[0] - other[0]) < 2.0 * dt &&
                    atom[1] < 1.6 * other[1] && other[1] < 1.6 * atom[1]) {
                    slot = j;
                    break;
                }
            }
            if (s > score[slot]) {
                score[slot] = s;
                at[slot] = i;
            }
        }
        // Stable, the best first.
        for (int i = 1; i < FT_STARTS; i++) {
            double s = score[i];
            unsigned a = at[i];
            int j = i;
            for (; j > 0 && score[j - 1] < s; j--) {
                score[j] = score[j - 1];
                at[j] = at[j - 1];
            }
            score[j] = s;
            at[j] = a;
        }
        bool good = score[0] > 0.0;
        double first[FT_LM] = {1.0, t[0], 3.0, dt};
        for (int i = 0; i < FT_STARTS; i++) {
            double* to = i == 0 ? th : others[i - 1];
            const double* atom = table + (ULL)at[i] * (4 + e);
            if (good && score[i] > 0.0) {
                to[0] = score[i] / atom[3];
                to[1] = atom[0];
                to[2] = atom[1];
                to[3] = atom[2];
            } else {
                for (int j = 0; j < FT_LM; j++) to[j] = good ? th[j] : first[j];
            }
        }
        return good;
    }
    __device__ void sample(const double* th, unsigned k, double*, double jac[2][FT_LM],
                           double* v) const {
        double peak = th[0], alpha = th[2], beta = th[3], d = t[k] - th[1];
        if (d <= 0.0) {
            for (int j = 0; j < FT_LM; j++) jac[0][j] = 0.0;
            v[0] = 0.0;
            return;
        }
        double tau = alpha * beta, u = d / tau;
        double unit = exp(alpha * (1.0 + log(u) - u)), f = peak * unit;
        jac[0][0] = unit;
        jac[0][1] = f * (1.0 / beta - alpha / d);
        jac[0][2] = f * log(u);
        jac[0][3] = f * (d - tau) / (beta * beta);
        v[0] = f;
    }
    __device__ void maps(const double* th, double scale, double* out) const {
        out[0] = scale * th[0] * exp(th[2] * (1.0 - log(th[2] * th[3])));
        out[1] = th[1];
        out[2] = th[2];
        out[3] = th[3];
    }
    __device__ void variances(const double* th, const double cov[FT_LM][FT_P], double scale,
                              double* var) const {
        double m[FT_LM];
        maps(th, scale, m);
        double g[4] = {1.0 / th[0], 0.0, -log(th[2] * th[3]), -th[2] / th[3]}, a = 0.0;
        for (int j = 0; j < 4; j++)
            for (int l = 0; l < 4; l++) a += g[j] * g[l] * cov[max(j, l)][min(j, l)];
        var[0] = m[0] * m[0] * a;
        var[1] = cov[1][1];
        var[2] = cov[2][2];
        var[3] = cov[3][3];
    }
};
