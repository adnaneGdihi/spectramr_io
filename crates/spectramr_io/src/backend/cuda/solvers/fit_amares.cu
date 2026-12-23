// `ft_amares`: `solvers/fit/cpu_amares.rs`. The table holds per line and quantity (amplitude,
// frequency, linewidth, phase) the free slot, ratio and offset; then FT_Q lower bounds, upper
// bounds and starts. One kernel per line count, so that a thread's local memory follows it: `N`
// parameters hold up to `N / 4` lines.

template <int N>
__device__ double ft_qassemble(const FtLines& s, const double* x, double a[N][N], double* g) {
    for (unsigned j = 0; j < s.q; j++) {
        g[j] = 0.0;
        for (unsigned l = 0; l <= j; l++) a[j][l] = 0.0;
    }
    FtWave w[N / 4];
    FtColumn col[N / 4][4];
    for (unsigned r = 0; r < s.k; r++) {
        double amp = ft_tied(s, x, r, 0);
        w[r] = {amp, ft_tied(s, x, r, 1), ft_tied(s, x, r, 2), ft_tied(s, x, r, 3)};
        // By amplitude, frequency, linewidth and phase.
        col[r][0] = {{1.0, 0.0}, 0};
        col[r][1] = {{0.0, 2.0 * FT_PI * amp}, 1};
        col[r][2] = {{-FT_PI * amp, 0.0}, 1};
        col[r][3] = {{0.0, amp}, 0};
    }
    ft_gram(s, w, col, [&](unsigned r, int i, unsigned o, int j, double v) {
        const double* row = s.map + 3 * (4 * r + i);
        const double* other = s.map + 3 * (4 * o + j);
        int p = (int)row[0], l = (int)other[0];
        v *= row[1] * other[1];
        if (r == o) {
            if (p >= l) a[p][l] += v;
        } else {
            // The transpose is the same entry when both columns share a slot.
            a[max(p, l)][min(p, l)] += p == l ? 2.0 * v : v;
        }
    });
    double2 sums[N / 4][2];
    double rr = ft_project(s, w, sums);
    for (unsigned r = 0; r < s.k; r++)
        for (unsigned j = 0; j < 4; j++) {
            const double* tie = s.map + 3 * (4 * r + j);
            g[(int)tie[0]] += tie[1] * ft_cmul(col[r][j].beta, sums[r][col[r][j].p]).x;
        }
    return rr;
}

template <int N>
__device__ void ft_qstart(const FtLines& s, double* x) {
    unsigned m = 2 * s.k;
    double n[N][N] = {}, b[N] = {}, d[N];
    FtWave w[N / 4];
    FtColumn col[N / 4][2];
    for (unsigned r = 0; r < s.k; r++) {
        w[r] = {0.0, ft_tied(s, x, r, 1), ft_tied(s, x, r, 2), 0.0};
        // The real and imaginary parts of each complex amplitude.
        col[r][0] = {{1.0, 0.0}, 0};
        col[r][1] = {{0.0, 1.0}, 0};
    }
    ft_gram(s, w, col, [&](unsigned r, int i, unsigned o, int j, double v) {
        unsigned row = 2 * r + i, column = 2 * o + j;
        if (row >= column) n[row][column] = v;
    });
    // At zero amplitude the residual is `-z`.
    double2 sums[N / 4][2];
    ft_project(s, w, sums);
    for (unsigned r = 0; r < s.k; r++) {
        b[2 * r] = -sums[r][0].x;
        b[2 * r + 1] = -sums[r][0].y;
    }
    if (!ft_factor(n, d, (int)m)) return;
    ft_sub(n, d, b, (int)m);
    for (unsigned r = 0; r < s.k; r++) {
        double found[2] = {hypot(b[2 * r], b[2 * r + 1]), atan2(b[2 * r + 1], b[2 * r])};
        for (int i = 0; i < 2; i++) {
            const double* t = s.map + 3 * (4 * r + 3 * i);
            if (t[1] == 1.0 && t[2] == 0.0) x[(int)t[0]] = found[i];
        }
    }
}

template <int N>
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
    double x[N] = {};
    for (unsigned j = 0; j < q; j++) x[j] = s.start[j];
    ft_qstart<N>(s, x);
    for (unsigned j = 0; j < q; j++) x[j] = fmin(fmax(x[j], s.lo[j]), s.hi[j]);
    double a[N][N], g[N], at[N][N], gt[N], b[N][N], d[N];
    double rr = ft_qassemble<N>(s, x, a, g), lam = 1e-3, nu = 2.0;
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
        if (!ft_factor(b, d, (int)q)) {
            lam *= nu;
            nu *= 2.0;
            continue;
        }
        double step[N], trial[N];
        for (unsigned j = 0; j < q; j++) step[j] = -g[j];
        ft_sub(b, d, step, (int)q);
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
        double next = ft_qassemble<N>(s, trial, at, gt);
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
                 : !ft_factor(a, d, (int)q)   ? 3.0
                 : !(rr <= limit * zz)    ? 3.0
                                          : 0.0;
    if (why != 0.0) {
        o[(last + 1) * hw] = make_float2(0.f, 0.f);
        o[(last + 2) * hw] = make_float2((float)why, 0.f);
        o[(last + 3) * hw] = make_float2((float)it, 0.f);
        return;
    }
    double noise = rr / (2 * s.n - q), var[N];
    for (unsigned j = 0; j < q; j++) {
        double unit[N] = {};
        unit[j] = 1.0;
        ft_sub(a, d, unit, (int)q);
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

template <int N>
__device__ void ft_amares_pixels(const float2* y, const double* table, float2* out,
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
        ft_amares_voxel<N>(s, max_iter, gtol, xtol, limit, o, hw);
    }
}

#define FT_AMARES_KERNEL(NAME, N)                                                            \
    extern "C" __global__ void NAME(const float2* y, const double* table, float2* out,       \
                                    unsigned e, unsigned skip, unsigned k, unsigned q,       \
                                    unsigned long long hw, double dt, unsigned max_iter,     \
                                    double gtol, double xtol, double limit, unsigned items) { \
        ft_amares_pixels<N>(y, table, out, e, skip, k, q, hw, dt, max_iter, gtol, xtol,      \
                            limit, items);                                                   \
    }
FT_AMARES_KERNEL(ft_amares2, 8)
FT_AMARES_KERNEL(ft_amares4, 16)
FT_AMARES_KERNEL(ft_amares8, FT_Q)
