// `ft_amares`: `solvers/fit/cpu_amares.rs`. The table holds per line and quantity (amplitude,
// frequency, linewidth, phase) the free slot, ratio and offset; then FT_Q lower bounds, upper
// bounds and starts.

#define FT_LINES 8
#define FT_Q 32
#define FT_PI 3.14159265358979323846

struct FtLines {
    unsigned k, q;
    const double *map, *lo, *hi, *start;
    const float2* y;  // the first sample that is fitted
    ULL stride;
    unsigned n;
    double t0, dt, scale;
};

__device__ bool ft_qfactor(double n[FT_Q][FT_Q], double* d, unsigned q) {
    for (unsigned j = 0; j < q; j++) {
        if (!(n[j][j] > 0.0 && isfinite(n[j][j]))) return false;
        d[j] = 1.0 / sqrt(n[j][j]);
    }
    for (unsigned j = 0; j < q; j++) {
        for (unsigned k = 0; k <= j; k++) n[j][k] *= d[j] * d[k];
        for (unsigned k = 0; k <= j; k++) {
            double v = n[j][k];
            for (unsigned l = 0; l < k; l++) v -= n[j][l] * n[k][l];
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

__device__ void ft_qsub(const double n[FT_Q][FT_Q], const double* d, double* b, unsigned q) {
    for (unsigned j = 0; j < q; j++) {
        b[j] *= d[j];
        for (unsigned l = 0; l < j; l++) b[j] -= n[j][l] * b[l];
        b[j] /= n[j][j];
    }
    for (int j = (int)q - 1; j >= 0; j--) {
        for (unsigned l = j + 1; l < q; l++) b[j] -= n[l][j] * b[l];
        b[j] /= n[j][j];
    }
    for (unsigned j = 0; j < q; j++) b[j] *= d[j];
}

__device__ double ft_tied(const FtLines& s, const double* x, unsigned r, unsigned j) {
    const double* t = s.map + 3 * (4 * r + j);
    return t[1] * x[(int)t[0]] + t[2];
}

__device__ double ft_qassemble(const FtLines& s, const double* x, double a[FT_Q][FT_Q],
                               double* g) {
    for (unsigned j = 0; j < s.q; j++) {
        g[j] = 0.0;
        for (unsigned l = 0; l <= j; l++) a[j][l] = 0.0;
    }
    double p[FT_LINES][4];
    for (unsigned r = 0; r < s.k; r++)
        for (unsigned j = 0; j < 4; j++) p[r][j] = ft_tied(s, x, r, j);
    double rr = 0.0, jac[2][FT_Q];
    for (unsigned n = 0; n < s.n; n++) {
        float2 v = s.y[n * s.stride];
        double zn[2] = {v.x / s.scale, v.y / s.scale}, t = s.t0 + s.dt * n, value[2] = {};
        for (unsigned j = 0; j < s.q; j++) jac[0][j] = jac[1][j] = 0.0;
        for (unsigned r = 0; r < s.k; r++) {
            double decay = exp(-FT_PI * p[r][2] * t), sn, cs;
            sincos(2.0 * FT_PI * p[r][1] * t + p[r][3], &sn, &cs);
            double ur = decay * cs, ui = decay * sn, sr = p[r][0] * ur, si = p[r][0] * ui;
            value[0] += sr;
            value[1] += si;
            double by[4][2] = {{ur, ui},
                               {-2.0 * FT_PI * t * si, 2.0 * FT_PI * t * sr},
                               {-FT_PI * t * sr, -FT_PI * t * si},
                               {-si, sr}};
            for (unsigned j = 0; j < 4; j++) {
                const double* tie = s.map + 3 * (4 * r + j);
                jac[0][(int)tie[0]] += tie[1] * by[j][0];
                jac[1][(int)tie[0]] += tie[1] * by[j][1];
            }
        }
        for (int c = 0; c < 2; c++) {
            double res = value[c] - zn[c];
            rr += res * res;
            for (unsigned j = 0; j < s.q; j++) {
                g[j] += jac[c][j] * res;
                for (unsigned l = 0; l <= j; l++) a[j][l] += jac[c][j] * jac[c][l];
            }
        }
    }
    return rr;
}

__device__ void ft_qstart(const FtLines& s, double* x) {
    unsigned m = 2 * s.k;
    double n[FT_Q][FT_Q] = {}, b[FT_Q] = {}, d[FT_Q], jac[2][FT_Q];
    for (unsigned i = 0; i < s.n; i++) {
        float2 v = s.y[i * s.stride];
        double zi[2] = {v.x / s.scale, v.y / s.scale}, t = s.t0 + s.dt * i;
        for (unsigned r = 0; r < s.k; r++) {
            double f = ft_tied(s, x, r, 1), width = ft_tied(s, x, r, 2), sn, cs;
            double decay = exp(-FT_PI * width * t);
            sincos(2.0 * FT_PI * f * t, &sn, &cs);
            double ur = decay * cs, ui = decay * sn;
            jac[0][2 * r] = ur;
            jac[0][2 * r + 1] = -ui;
            jac[1][2 * r] = ui;
            jac[1][2 * r + 1] = ur;
        }
        for (int c = 0; c < 2; c++)
            for (unsigned j = 0; j < m; j++) {
                b[j] += jac[c][j] * zi[c];
                for (unsigned l = 0; l <= j; l++) n[j][l] += jac[c][j] * jac[c][l];
            }
    }
    if (!ft_qfactor(n, d, m)) return;
    ft_qsub(n, d, b, m);
    for (unsigned r = 0; r < s.k; r++) {
        double found[2] = {hypot(b[2 * r], b[2 * r + 1]), atan2(b[2 * r + 1], b[2 * r])};
        for (int i = 0; i < 2; i++) {
            const double* t = s.map + 3 * (4 * r + 3 * i);
            if (t[1] == 1.0 && t[2] == 0.0) x[(int)t[0]] = found[i];
        }
    }
}

__device__ void ft_amares_voxel(const FtLines& s, unsigned max_iter, double gtol, double xtol,
                                double limit, float2* o, ULL hw) {
    unsigned k = s.k, q = s.q, last = 8 * k;
    for (unsigned i = 0; i < last + 4; i++) o[i * hw] = FT_NAN;
    double zz = 0.0;
    for (unsigned n = 0; n < s.n; n++) {
        float2 v = s.y[n * s.stride];
        double re = v.x / s.scale, im = v.y / s.scale;
        zz += re * re + im * im;
    }
    double x[FT_Q] = {};
    for (unsigned j = 0; j < q; j++) x[j] = s.start[j];
    ft_qstart(s, x);
    for (unsigned j = 0; j < q; j++) x[j] = fmin(fmax(x[j], s.lo[j]), s.hi[j]);
    double a[FT_Q][FT_Q], g[FT_Q], at[FT_Q][FT_Q], gt[FT_Q], b[FT_Q][FT_Q], d[FT_Q];
    double rr = ft_qassemble(s, x, a, g), lam = 1e-3, nu = 2.0;
    unsigned it = 0;
    bool converged = false;
    while (it < max_iter) {
        double cosine = 0.0;
        for (unsigned j = 0; j < q; j++) cosine = fmax(cosine, fabs(g[j]) / sqrt(a[j][j] * rr));
        if (rr <= 1e-24 * zz || cosine <= gtol) {
            converged = true;
            break;
        }
        it++;
        for (unsigned j = 0; j < q; j++)
            for (unsigned l = 0; l <= j; l++) b[j][l] = a[j][l];
        for (unsigned j = 0; j < q; j++) b[j][j] += lam * a[j][j];
        if (!ft_qfactor(b, d, q)) {
            lam *= nu;
            nu *= 2.0;
            continue;
        }
        double step[FT_Q], trial[FT_Q];
        for (unsigned j = 0; j < q; j++) step[j] = -g[j];
        ft_qsub(b, d, step, q);
        double small = 0.0, size = 0.0, predicted = 0.0;
        for (unsigned j = 0; j < q; j++) {
            trial[j] = fmin(fmax(x[j] + step[j], s.lo[j]), s.hi[j]);
            double dj = trial[j] - x[j];
            small += a[j][j] * dj * dj;
            size += a[j][j] * x[j] * x[j];
            predicted += dj * (lam * a[j][j] * dj - g[j]);
        }
        if (sqrt(small) <= xtol * (sqrt(size) + xtol)) {
            converged = true;
            break;
        }
        double next = ft_qassemble(s, trial, at, gt);
        if (next < rr) {
            double rho = predicted > 0.0 ? (rr - next) / predicted : 0.0, c = 2.0 * rho - 1.0;
            lam *= max(1.0 - c * c * c, 1.0 / 3.0);
            nu = 2.0;
            rr = next;
            for (unsigned j = 0; j < q; j++) {
                x[j] = trial[j];
                g[j] = gt[j];
                for (unsigned l = 0; l <= j; l++) a[j][l] = at[j][l];
            }
        } else {
            lam *= nu;
            nu *= 2.0;
        }
    }
    bool inside = true;
    for (unsigned j = 0; j < q; j++) inside = inside && x[j] > s.lo[j] && x[j] < s.hi[j];
    double why = !inside                  ? 2.0
                 : !converged             ? 5.0
                 : !ft_qfactor(a, d, q)   ? 3.0
                 : !(rr <= limit * zz)    ? 3.0
                                          : 0.0;
    if (why != 0.0) {
        o[(last + 1) * hw] = make_float2(0.f, 0.f);
        o[(last + 2) * hw] = make_float2((float)why, 0.f);
        o[(last + 3) * hw] = make_float2((float)it, 0.f);
        return;
    }
    double noise = rr / (2 * s.n - q), var[FT_Q];
    for (unsigned j = 0; j < q; j++) {
        double unit[FT_Q] = {};
        unit[j] = 1.0;
        ft_qsub(a, d, unit, q);
        var[j] = noise * unit[j];
    }
    for (unsigned r = 0; r < k; r++) {
        double p[4], v[4];
        for (unsigned j = 0; j < 4; j++) {
            const double* t = s.map + 3 * (4 * r + j);
            p[j] = t[1] * x[(int)t[0]] + t[2];
            v[j] = t[1] * t[1] * var[(int)t[0]];
        }
        if (p[0] < 0.0) {
            p[0] = -p[0];
            p[3] += FT_PI;
        }
        p[3] -= 2.0 * FT_PI * round(p[3] / (2.0 * FT_PI));
        p[0] *= s.scale;
        v[0] *= s.scale * s.scale;
        for (unsigned j = 0; j < 4; j++) {
            o[(j * k + r) * hw] = make_float2((float)p[j], 0.f);
            o[(4 * k + 4 * r + j) * hw] = make_float2((float)sqrt(v[j]), 0.f);
        }
    }
    o[last * hw] = make_float2((float)(sqrt(rr) * s.scale), 0.f);
    o[(last + 1) * hw] = make_float2(1.f, 0.f);
    o[(last + 2) * hw] = make_float2(0.f, 0.f);
    o[(last + 3) * hw] = make_float2((float)it, 0.f);
}

extern "C" __global__ void ft_amares(const float2* y, const double* table, float2* out,
                                     unsigned e, unsigned skip, unsigned k, unsigned q,
                                     unsigned long long hw, double dt, unsigned max_iter,
                                     double gtol, double xtol, double limit, unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    const double* rest = table + 12 * k;
    ULL planes = 8ULL * k + 4;
    SV_ITEMS(it, items) {
        const float2* first = y + it * (ULL)e * hw + skip * hw + px;
        double scale = 0.0;
        bool finite = true;
        for (unsigned n = 0; n < e - skip; n++) {
            float2 v = first[n * hw];
            double re = v.x, im = v.y;
            finite = finite && isfinite(re) && isfinite(im);
            scale = fmax(scale, hypot(re, im));
        }
        float2* o = out + it * planes * hw + px;
        if (!(finite && scale > 0.0)) {
            for (unsigned i = 0; i < planes; i++) o[i * hw] = FT_NAN;
            o[(8 * k + 1) * hw] = make_float2(0.f, 0.f);
            o[(8 * k + 2) * hw] = make_float2(1.f, 0.f);
            o[(8 * k + 3) * hw] = make_float2(0.f, 0.f);
            continue;
        }
        FtLines s = {k, q, table, rest, rest + FT_Q, rest + 2 * FT_Q, first, hw,
                     e - skip, dt * skip, dt, scale};
        ft_amares_voxel(s, max_iter, gtol, xtol, limit, o, hw);
    }
}
