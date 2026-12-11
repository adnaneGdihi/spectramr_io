// eigh_top.rs on one device thread: the reduction with reflectors kept, the largest
// eigenvalue by Sturm bisection, its vector by inverse iteration, the reflectors applied back.
// Scratch beyond Eg: d, ia, ic, ib, ib2, sw, z (n doubles each, stride st).
struct EgTop {
    double *d, *ia, *ic, *ib, *ib2, *sw, *z;
};

// Returns the diagonal in t.d, |s_k| in e and the phases in u.
__device__ int eg_reduce(const Eg& g, const EgTop& t, const double2* a, u64 sa) {
    int n = g.n; u64 st = g.st;
    int bad = eg_load(g, a, sa);
    if (bad) return bad;
    eg_tridiag(g, 0);
    double2 ph = cone();
    for (int k = 0; k < n; ++k) {
        AT(t.d, k) = AT(g.b, k * n + k).x;
        AT(g.u, k) = ph;
        AT(g.e, k) = 0.0;
        if (k + 1 < n) {
            double2 s = AT(g.b, (k + 1) * n + k);
            double r = cabs64(s);
            AT(g.e, k) = r;
            if (r > 0.0) ph = cmul(ph, cdivr(s, r));
        }
    }
    return 0;
}

// v = Q D z (v with its own stride sv).
__device__ void eg_back(const Eg& g, const double* z, double2* v, u64 sv) {
    int n = g.n; u64 st = g.st;
    for (int k = 0; k < n; ++k) v[(u64)k * sv] = cs(AT(g.u, k), AT(z, k));
    for (int k = n - 3; k >= 0; --k) {
        double beta = AT(g.hb, k);
        if (beta == 0.0) continue;
        int m = n - k - 1;
        double2 acc = cz();
        for (int j = 0; j < m; ++j) acc = cadd(acc, cmul(cconj(AT(g.hv, k * n + j)), v[(u64)(k + 1 + j) * sv]));
        double2 tt = sc(beta, acc);
        for (int j = 0; j < m; ++j) {
            double2* y = &v[(u64)(k + 1 + j) * sv];
            *y = csub(*y, cmul(tt, AT(g.hv, k * n + j)));
        }
    }
}

__device__ int eg_below(const double* d, const double* e, int n, double x, u64 st) {
    double tiny = 2.2250738585072014e-308, q = AT(d, 0) - x;
    int c = q < 0.0;
    for (int i = 1; i < n; ++i) {
        if (fabs(q) < tiny) q = -tiny;
        q = AT(d, i) - x - AT(e, i - 1) * AT(e, i - 1) / q;
        c += q < 0.0;
    }
    return c;
}

__device__ double eg_kth(const double* d, const double* e, int n, int k, u64 st) {
    double lo = __longlong_as_double(0x7ff0000000000000LL), hi = -lo;
    for (int i = 0; i < n; ++i) {
        double r = fabs(AT(e, i)) + (i > 0 ? fabs(AT(e, i - 1)) : 0.0);
        lo = fmin(lo, AT(d, i) - r);
        hi = fmax(hi, AT(d, i) + r);
    }
    for (int it = 0; it < 128; ++it) {
        double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        if (eg_below(d, e, n, mid, st) > k) hi = mid; else lo = mid;
    }
    return 0.5 * (lo + hi);
}

// Modified Gram-Schmidt of z against `np` rows of prev (row r at prev + r * n * sp, stride sp).
__device__ void eg_orth(double* z, const double* prev, int np, int n, u64 st, u64 sp) {
    for (int r = 0; r < np; ++r) {
        const double* q = prev + (u64)r * n * sp;
        double p = LA_NZ;
        for (int j = 0; j < n; ++j) p += q[(u64)j * sp] * AT(z, j);
        for (int j = 0; j < n; ++j) AT(z, j) -= p * q[(u64)j * sp];
    }
}

// inverse_iteration into t.z.
__device__ void eg_inverse(const EgTop& t, const double* e, int n, double lam, int seed,
                           const double* prev, int np, u64 st, u64 sp) {
    const double* d = t.d;
    double *a = t.ia, *c = t.ic, *b = t.ib, *b2 = t.ib2, *sw = t.sw, *z = t.z;
    double eps = 2.220446049250313e-16, norm = 0.0;
    for (int i = 0; i < n; ++i) norm = fmax(norm, fabs(AT(d, i)) + fabs(AT(e, i)));
    double floor_ = norm > 0.0 ? eps * norm : 1.0;
    for (int i = 0; i < n; ++i) {
        AT(a, i) = AT(d, i) - lam;
        AT(b2, i) = 0.0;
        AT(sw, i) = 0.0;
        if (i + 1 < n) { AT(c, i) = AT(e, i); AT(b, i) = AT(e, i); }
    }
    for (int i = 0; i + 1 < n; ++i) {
        if (fabs(AT(a, i)) >= fabs(AT(c, i))) {
            if (AT(a, i) == 0.0) AT(a, i) = floor_;
            double f = AT(c, i) / AT(a, i);
            AT(c, i) = f;
            AT(a, i + 1) -= f * AT(b, i);
        } else {
            double f = AT(a, i) / AT(c, i);
            AT(a, i) = AT(c, i);
            AT(c, i) = f;
            double tt = AT(b, i);
            AT(b, i) = AT(a, i + 1);
            AT(a, i + 1) = tt - f * AT(a, i + 1);
            if (i + 2 < n) { AT(b2, i) = AT(b, i + 1); AT(b, i + 1) *= -f; }
            AT(sw, i) = 1.0;
        }
    }
    if (fabs(AT(a, n - 1)) < floor_) AT(a, n - 1) = floor_;
    for (int i = 0; i < n; ++i) {
        int k = i + 3 * seed;
        AT(z, i) = 1.0 + 0.5 * ((double)(k * 7 % 11) / 11.0) - 0.3 * (double)((i * seed) % 2);
    }
    eg_orth(z, prev, np, n, st, sp);
    for (int it = 0; it < 3; ++it) {
        for (int i = 0; i + 1 < n; ++i) {
            if (AT(sw, i) != 0.0) { double x = AT(z, i); AT(z, i) = AT(z, i + 1); AT(z, i + 1) = x; }
            AT(z, i + 1) -= AT(c, i) * AT(z, i);
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = AT(z, i);
            if (i + 1 < n) s -= AT(b, i) * AT(z, i + 1);
            if (i + 2 < n) s -= AT(b2, i) * AT(z, i + 2);
            AT(z, i) = s / AT(a, i);
        }
        eg_orth(z, prev, np, n, st, sp);
        eg_orth(z, prev, np, n, st, sp);
        double m = 0.0;
        for (int i = 0; i < n; ++i) m = fmax(m, fabs(AT(z, i)));
        if (m > 0.0) for (int i = 0; i < n; ++i) AT(z, i) /= m;
    }
    double s = LA_NZ;
    for (int i = 0; i < n; ++i) s += AT(z, i) * AT(z, i);
    s = __dsqrt_rn(s);
    if (s > 0.0) for (int i = 0; i < n; ++i) AT(z, i) /= s;
}

// Eigh::top: the largest eigenvalue into *lam and its unit vector into v (stride sv).
__device__ int eg_top(const Eg& g, const EgTop& t, const double2* a, u64 sa, double2* v, u64 sv,
                      double* lam) {
    int bad = eg_reduce(g, t, a, sa);
    if (bad) return bad;
    *lam = eg_kth(t.d, g.e, g.n, g.n - 1, g.st);
    eg_inverse(t, g.e, g.n, *lam, 0, 0, 0, g.st, 1);
    eg_back(g, t.z, v, sv);
    return 0;
}

// keep_threshold: rel * top, never below 16 n eps |top|.
__device__ __forceinline__ double eg_keep_threshold(double rel, double top, int n) {
    return fmax(rel * top, 16.0 * (double)n * 2.220446049250313e-16 * fabs(top));
}
