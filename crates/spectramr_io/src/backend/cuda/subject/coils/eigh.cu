// kernels/linalg/eigh.rs and eigh_top.rs on one device thread, statement for statement in
// float64 (Householder to a real tridiagonal, JAMA tql2 with the selection sort, or the Sturm
// bisection + inverse iteration of `top` / `top_subspace`), so a matrix gives the host's bits.
// Every array is the thread's slice of a workspace laid out element-major with stride `st`
// (element i at p[i * st]), so a warp's threads touch consecutive words.
// Returns 0, EG_NONFINITE for a non-finite input, EG_QL when tql2 does not converge.
#define EG_NONFINITE 1
#define EG_QL 2
#define AT(p, i) (p)[(u64)(i) * st]

struct Eg {
    double2 *b, *u, *p, *hv;
    double *e, *hb;
    u64 st;
    int n;
};

__device__ int eg_load(const Eg& g, const double2* a, u64 sa) {
    int n = g.n; u64 st = g.st;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double2 x = a[(u64)(i * n + j) * sa];
            if (!cfinite(x)) return EG_NONFINITE;
            AT(g.b, i * n + j) = x;
            AT(g.b, j * n + i) = cconj(x);
        }
        AT(g.b, i * n + i).y = 0.0;
    }
    return 0;
}

// Householder reduction of b; reflectors applied to the rows of q (stride st) or recorded.
__device__ void eg_tridiag(const Eg& g, double2* q) {
    int n = g.n; u64 st = g.st;
    for (int k = 0; k + 2 < n; ++k) {
        int m = n - k - 1;
        double scale = 0.0;
        for (int i = k + 1; i < n; ++i) scale = fmax(scale, cabs64(AT(g.b, i * n + k)));
        if (scale == 0.0) {
            if (!q) AT(g.hb, k) = 0.0;
            continue;
        }
        double r2 = 0.0;
        for (int t = 0; t < m; ++t) {
            AT(g.u, t) = AT(g.b, (k + 1 + t) * n + k);
            r2 += cnorm(cdivr(AT(g.u, t), scale));
        }
        double r = scale * __dsqrt_rn(r2);
        double2 alpha = AT(g.u, 0);
        double aa = cabs64(alpha);
        double2 phi = aa > 0.0 ? cdivr(alpha, aa) : cone();
        AT(g.u, 0) = cadd(alpha, cs(phi, r));
        double beta = 1.0 / (r * (r + aa));
        for (int i = 0; i < m; ++i) {
            double2 acc = cz();
            for (int j = 0; j < m; ++j) acc = cadd(acc, cmul(AT(g.b, (k + 1 + i) * n + k + 1 + j), AT(g.u, j)));
            AT(g.p, i) = sc(beta, acc);
        }
        double up = LA_NZ;
        for (int i = 0; i < m; ++i) up += cmul(cconj(AT(g.u, i)), AT(g.p, i)).x;
        double h = 0.5 * beta * up;
        for (int i = 0; i < m; ++i) AT(g.p, i) = csub(AT(g.p, i), sc(h, AT(g.u, i)));
        for (int i = 0; i < m; ++i) {
            double2 ui = AT(g.u, i), pi = AT(g.p, i);
            for (int j = 0; j < m; ++j) {
                double2* x = &AT(g.b, (k + 1 + i) * n + k + 1 + j);
                *x = csub(*x, cadd(cmul(ui, cconj(AT(g.p, j))), cmul(pi, cconj(AT(g.u, j)))));
            }
        }
        AT(g.b, (k + 1) * n + k) = cs(cneg(phi), r);
        AT(g.b, k * n + k + 1) = cconj(cs(cneg(phi), r));
        for (int i = k + 2; i < n; ++i) { AT(g.b, i * n + k) = cz(); AT(g.b, k * n + i) = cz(); }
        if (q) {
            for (int row = 0; row < n; ++row) {
                double2 acc = cz();
                for (int j = 0; j < m; ++j) acc = cadd(acc, cmul(AT(q, row * n + k + 1 + j), AT(g.u, j)));
                double2 t = cs(acc, beta);
                for (int j = 0; j < m; ++j) {
                    double2* x = &AT(q, row * n + k + 1 + j);
                    *x = csub(*x, cmul(t, cconj(AT(g.u, j))));
                }
            }
        } else {
            for (int t = 0; t < m; ++t) AT(g.hv, k * n + t) = AT(g.u, t);
            AT(g.hb, k) = beta;
        }
    }
}

// JAMA tql2 on (d, e), rotating the columns of v.
__device__ int eg_tql2(double* d, double* e, double2* v, int n, u64 st) {
    double f = 0.0, tst1 = 0.0, eps = 2.220446049250313e-16;
    for (int l = 0; l < n; ++l) {
        tst1 = fmax(tst1, fabs(AT(d, l)) + fabs(AT(e, l)));
        int m = l;
        while (m < n - 1 && fabs(AT(e, m)) > eps * tst1) ++m;
        if (m > l) {
            int iter = 0;
            for (;;) {
                if (++iter > 60) return EG_QL;
                double g = AT(d, l);
                double p = (AT(d, l + 1) - g) / (2.0 * AT(e, l));
                double r = hypot64_cr(p, 1.0);
                if (p < 0.0) r = -r;
                AT(d, l) = AT(e, l) / (p + r);
                AT(d, l + 1) = AT(e, l) * (p + r);
                double dl1 = AT(d, l + 1), h = g - AT(d, l);
                for (int i = l + 2; i < n; ++i) AT(d, i) -= h;
                f += h;
                p = AT(d, m);
                double c = 1.0, c2 = 1.0, c3 = 1.0, el1 = AT(e, l + 1), s = 0.0, s2 = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    c3 = c2; c2 = c; s2 = s;
                    double gg = c * AT(e, i), hh = c * p;
                    r = hypot64_cr(p, AT(e, i));
                    AT(e, i + 1) = s * r;
                    s = AT(e, i) / r;
                    c = p / r;
                    p = c * AT(d, i) - s * gg;
                    AT(d, i + 1) = hh + s * (c * gg + s * AT(d, i));
                    for (int row = 0; row < n; ++row) {
                        double2 hv = AT(v, row * n + i + 1), x = AT(v, row * n + i);
                        AT(v, row * n + i + 1) = cadd(cs(x, s), cs(hv, c));
                        AT(v, row * n + i) = csub(cs(x, c), cs(hv, s));
                    }
                }
                p = -s * s2 * c3 * el1 * AT(e, l) / dl1;
                AT(e, l) = s * p;
                AT(d, l) = c * p;
                if (fabs(AT(e, l)) <= eps * tst1) break;
            }
        }
        AT(d, l) += f;
        AT(e, l) = 0.0;
    }
    return 0;
}

// Eigh::run: ascending w, eigenvectors in the columns of v (both stride st).
__device__ int eg_run(const Eg& g, const double2* a, u64 sa, double* w, double2* v) {
    int n = g.n; u64 st = g.st;
    int bad = eg_load(g, a, sa);
    if (bad) return bad;
    for (int i = 0; i < n * n; ++i) AT(v, i) = cz();
    for (int i = 0; i < n; ++i) AT(v, i * n + i) = cone();
    eg_tridiag(g, v);
    for (int i = 0; i < n; ++i) AT(w, i) = AT(g.b, i * n + i).x;
    double2 d = cone();
    for (int k = 0; k + 1 < n; ++k) {
        double2 s = AT(g.b, (k + 1) * n + k);
        double r = cabs64(s);
        AT(g.e, k) = r;
        if (r > 0.0) d = cmul(d, cdivr(s, r));
        for (int row = 0; row < n; ++row) AT(v, row * n + k + 1) = cmul(AT(v, row * n + k + 1), d);
    }
    if (n > 0) AT(g.e, n - 1) = 0.0;
    bad = eg_tql2(w, g.e, v, n, st);
    if (bad) return bad;
    for (int i = 0; i < n; ++i) {
        int k = i;
        for (int j = i; j < n; ++j) if (AT(w, j) < AT(w, k)) k = j;
        if (k != i) {
            double t = AT(w, i); AT(w, i) = AT(w, k); AT(w, k) = t;
            for (int row = 0; row < n; ++row) {
                double2 z = AT(v, row * n + i);
                AT(v, row * n + i) = AT(v, row * n + k);
                AT(v, row * n + k) = z;
            }
        }
    }
    return 0;
}

// fix_phase: column j of v rotated so its first component above tiny * max|v_j| is real > 0.
__device__ void eg_fix_phase(double2* v, int n, int j, double tiny, u64 st) {
    double big = 0.0;
    for (int i = 0; i < n; ++i) big = fmax(big, cabs64(AT(v, i * n + j)));
    for (int i = 0; i < n; ++i) {
        double2 z = AT(v, i * n + j);
        if (cabs_gt(z, tiny * big)) {
            double2 rot = cdivr(cconj(z), cabs64(z));
            for (int row = 0; row < n; ++row) AT(v, row * n + j) = cmul(AT(v, row * n + j), rot);
            return;
        }
    }
}
