// eigh.cu's eg_run and eg_fix_phase spread over one block per matrix, with the same bits. Every
// fold (max, sum, running product, the tql2 scalar recurrence, the selection sort) runs on
// thread 0 in eg_run's order over terms that are pure functions of their element; only element-
// wise independent work is spread: the per-element terms, the rank-2 and reflector updates, and
// the rotations and swaps of v, each row of which takes eg_run's sequence in eg_run's order.
// Every array has stride 1; t, c, s and w, e hold n doubles, ph n complex, sw n ints.

struct Eb {
    double2 *b, *v, *u, *p, *ph;
    double *w, *e, *t, *c, *s, *bc;
    int *ctl, *sw;
    int n, tid, nt;
};

// Doubles of one matrix's block workspace, in complex words (b, v, u, p, ph, then w, e, t, c, s,
// 8 broadcast doubles, 4 control ints and n swap ints).
__device__ __forceinline__ u64 eb_words(u64 n) { return 2 * n * n + 7 * n + 8; }

__device__ __forceinline__ Eb eb_make(double2* z, int n, int tid, int nt) {
    u64 nn = (u64)n * n;
    double* r = (double*)(z + 2 * nn + 3 * (u64)n);
    int* ints = (int*)(r + 5 * (u64)n + 8);
    return {z,     z + nn,    z + 2 * nn, z + 2 * nn + n, z + 2 * nn + 2 * (u64)n,
            r,     r + n,     r + 2 * (u64)n, r + 3 * (u64)n, r + 4 * (u64)n,
            r + 5 * (u64)n, ints, ints + 4, n, tid, nt};
}

// eg_load and the identity v, an element each; false when this thread met a non-finite entry.
template <typename V>
__device__ bool eb_load(const Eb& g, const V* a) {
    int n = g.n;
    bool finite = true;
    for (u64 x = g.tid; x < (u64)n * n; x += g.nt) {
        int i = (int)(x / n), j = (int)(x % n);
        g.v[x] = i == j ? cone() : cz();
        if (j > i) continue;
        double2 y = make_double2((double)a[x].x, (double)a[x].y);
        if (!cfinite(y)) { finite = false; continue; }
        if (i == j) {
            g.b[x] = make_double2(y.x, 0.0);
        } else {
            g.b[x] = y;
            g.b[(u64)j * n + i] = cconj(y);
        }
    }
    return finite;
}

// eg_tridiag(g, v): one Householder step k at a time, five barriers per step.
__device__ void eb_tridiag(const Eb& g) {
    int n = g.n, tid = g.tid, nt = g.nt;
    double2 *b = g.b, *u = g.u, *p = g.p, *v = g.v;
    double *t = g.t, *bc = g.bc;
    for (int k = 0; k + 2 < n; ++k) {
        int m = n - k - 1;
        for (int i = k + 1 + tid; i < n; i += nt) t[i] = cabs64(b[i * n + k]);
        for (int q = tid; q < m; q += nt) u[q] = b[(k + 1 + q) * n + k];
        __syncthreads();
        if (tid == 0) {
            double scale = 0.0;
            for (int i = k + 1; i < n; ++i) scale = fmax(scale, t[i]);
            bc[0] = scale;
        }
        __syncthreads();
        double scale = bc[0];
        if (scale == 0.0) continue;
        for (int q = tid; q < m; q += nt) t[q] = cnorm(cdivr(u[q], scale));
        __syncthreads();
        if (tid == 0) {
            double r2 = 0.0;
            for (int q = 0; q < m; ++q) r2 += t[q];
            double r = scale * __dsqrt_rn(r2);
            double2 alpha = u[0];
            double aa = cabs64(alpha);
            double2 phi = aa > 0.0 ? cdivr(alpha, aa) : cone();
            u[0] = cadd(alpha, cs(phi, r));
            bc[1] = 1.0 / (r * (r + aa));
            bc[2] = r;
            bc[3] = phi.x;
            bc[4] = phi.y;
        }
        __syncthreads();
        double beta = bc[1];
        for (int i = tid; i < m; i += nt) {
            double2 acc = cz();
            for (int j = 0; j < m; ++j) acc = cadd(acc, cmul(b[(k + 1 + i) * n + k + 1 + j], u[j]));
            p[i] = sc(beta, acc);
        }
        __syncthreads();
        for (int i = tid; i < m; i += nt) t[i] = cmul(cconj(u[i]), p[i]).x;
        __syncthreads();
        if (tid == 0) {
            double up = LA_NZ;
            for (int i = 0; i < m; ++i) up += t[i];
            bc[5] = 0.5 * beta * up;
        }
        __syncthreads();
        double h = bc[5];
        for (int i = tid; i < m; i += nt) p[i] = csub(p[i], sc(h, u[i]));
        __syncthreads();
        for (int x = tid; x < m * m; x += nt) {
            int i = x / m, j = x % m;
            double2* y = &b[(k + 1 + i) * n + k + 1 + j];
            *y = csub(*y, cadd(cmul(u[i], cconj(p[j])), cmul(p[i], cconj(u[j]))));
        }
        if (tid == 0) {
            double2 nr = cs(cneg(make_double2(bc[3], bc[4])), bc[2]);
            b[(k + 1) * n + k] = nr;
            b[k * n + k + 1] = cconj(nr);
        }
        for (int i = k + 2 + tid; i < n; i += nt) { b[i * n + k] = cz(); b[k * n + i] = cz(); }
        for (int row = tid; row < n; row += nt) {
            double2 acc = cz();
            for (int j = 0; j < m; ++j) acc = cadd(acc, cmul(v[row * n + k + 1 + j], u[j]));
            double2 tt = cs(acc, beta);
            for (int j = 0; j < m; ++j) {
                double2* y = &v[row * n + k + 1 + j];
                *y = csub(*y, cmul(tt, cconj(u[j])));
            }
        }
        __syncthreads();
    }
}

// eg_tql2's scalar recurrence on thread 0, resumable: each call runs up to the next QL sweep,
// leaves its rotations (c[i], s[i]) for i in [lo, hi], and returns 1; 0 when done, -1 when an
// eigenvalue takes more than 60 sweeps. The rotations of v never feed back into (d, e).
struct Tq {
    int l, m, iter, pending;
    double f, tst1;
};

__device__ int tq_next(Tq& q, double* d, double* e, int n, double* rc, double* rs, int* lo, int* hi) {
    double eps = 2.220446049250313e-16;
    while (q.l < n) {
        int l = q.l;
        if (!q.pending) {
            q.tst1 = fmax(q.tst1, fabs(d[l]) + fabs(e[l]));
            int m = l;
            while (m < n - 1 && fabs(e[m]) > eps * q.tst1) ++m;
            if (m == l) {
                d[l] += q.f;
                e[l] = 0.0;
                ++q.l;
                continue;
            }
            q.m = m;
            q.iter = 0;
            q.pending = 1;
        }
        if (++q.iter > 60) return -1;
        int m = q.m;
        double g = d[l];
        double p = (d[l + 1] - g) / (2.0 * e[l]);
        double r = hypot64_cr(p, 1.0);
        if (p < 0.0) r = -r;
        d[l] = e[l] / (p + r);
        d[l + 1] = e[l] * (p + r);
        double dl1 = d[l + 1], h = g - d[l];
        for (int i = l + 2; i < n; ++i) d[i] -= h;
        q.f += h;
        p = d[m];
        double c = 1.0, c2 = 1.0, c3 = 1.0, el1 = e[l + 1], s = 0.0, s2 = 0.0;
        for (int i = m - 1; i >= l; --i) {
            c3 = c2; c2 = c; s2 = s;
            double gg = c * e[i], hh = c * p;
            r = hypot64_cr(p, e[i]);
            e[i + 1] = s * r;
            s = e[i] / r;
            c = p / r;
            p = c * d[i] - s * gg;
            d[i + 1] = hh + s * (c * gg + s * d[i]);
            rc[i] = c;
            rs[i] = s;
        }
        p = -s * s2 * c3 * el1 * e[l] / dl1;
        e[l] = s * p;
        d[l] = c * p;
        if (fabs(e[l]) <= eps * q.tst1) {
            d[l] += q.f;
            e[l] = 0.0;
            ++q.l;
            q.pending = 0;
        }
        *lo = l;
        *hi = m - 1;
        return 1;
    }
    return 0;
}

// eg_run: ascending w, eigenvectors in the columns of v, after b is loaded and v is I.
// Returns 0 or EG_QL, the same on every thread.
__device__ int eb_run(const Eb& g) {
    int n = g.n, tid = g.tid, nt = g.nt;
    double2 *b = g.b, *v = g.v, *ph = g.ph;
    double *w = g.w, *e = g.e, *t = g.t;
    eb_tridiag(g);
    for (int i = tid; i < n; i += nt) w[i] = b[i * n + i].x;
    for (int k = tid; k + 1 < n; k += nt) t[k] = cabs64(b[(k + 1) * n + k]);
    __syncthreads();
    if (tid == 0) {
        double2 d = cone();
        for (int k = 0; k + 1 < n; ++k) {
            double r = t[k];
            e[k] = r;
            if (r > 0.0) d = cmul(d, cdivr(b[(k + 1) * n + k], r));
            ph[k] = d;
        }
        if (n > 0) e[n - 1] = 0.0;
    }
    __syncthreads();
    for (int x = tid; x < n * (n - 1); x += nt) {
        int row = x / (n - 1), k = x % (n - 1);
        v[row * n + k + 1] = cmul(v[row * n + k + 1], ph[k]);
    }
    Tq q = {0, 0, 0, 0, 0.0, 0.0};
    int state;
    for (;;) {
        __syncthreads();
        if (tid == 0) g.ctl[0] = tq_next(q, w, e, n, g.c, g.s, &g.ctl[1], &g.ctl[2]);
        __syncthreads();
        state = g.ctl[0];
        if (state != 1) break;
        int lo = g.ctl[1], hi = g.ctl[2];
        for (int row = tid; row < n; row += nt) {
            double2* vr = v + row * n;
            for (int i = hi; i >= lo; --i) {
                double c = g.c[i], s = g.s[i];
                double2 hv = vr[i + 1], x = vr[i];
                vr[i + 1] = cadd(cs(x, s), cs(hv, c));
                vr[i] = csub(cs(x, c), cs(hv, s));
            }
        }
    }
    if (state < 0) return EG_QL;
    if (tid == 0) {
        for (int i = 0; i < n; ++i) {
            int k = i;
            for (int j = i; j < n; ++j) if (w[j] < w[k]) k = j;
            g.sw[i] = k;
            if (k != i) { double x = w[i]; w[i] = w[k]; w[k] = x; }
        }
    }
    __syncthreads();
    for (int row = tid; row < n; row += nt) {
        for (int i = 0; i < n; ++i) {
            int k = g.sw[i];
            if (k != i) { double2 z = v[row * n + i]; v[row * n + i] = v[row * n + k]; v[row * n + k] = z; }
        }
    }
    __syncthreads();
    return 0;
}

// eg_fix_phase(v, n, col(j), tiny) for each j < kc, the columns at once (each touches only its
// own): the rotation of column j into ph[j] with sw[j] = 1, or sw[j] = 0 when none applies.
// Scratch: 2 kc n doubles in tmp (b's words are free after eb_run).
__device__ void eb_fix_phase(const Eb& g, int kc, int col0, int dir, double tiny, double* tmp) {
    int n = g.n, tid = g.tid, nt = g.nt;
    double* hit = tmp + kc * n;
    for (int x = tid; x < kc * n; x += nt) {
        int j = x / n, i = x % n;
        tmp[x] = cabs64(g.v[i * n + col0 + dir * j]);
    }
    __syncthreads();
    for (int j = tid; j < kc; j += nt) {
        double big = 0.0;
        for (int i = 0; i < n; ++i) big = fmax(big, tmp[j * n + i]);
        g.t[j] = big;
    }
    __syncthreads();
    for (int x = tid; x < kc * n; x += nt) {
        int j = x / n, i = x % n;
        hit[x] = cabs_gt(g.v[i * n + col0 + dir * j], tiny * g.t[j]) ? 1.0 : 0.0;
    }
    __syncthreads();
    for (int j = tid; j < kc; j += nt) {
        g.sw[j] = 0;
        for (int i = 0; i < n; ++i) {
            if (hit[j * n + i] != 0.0) {
                double2 z = g.v[i * n + col0 + dir * j];
                g.ph[j] = cdivr(cconj(z), cabs64(z));
                g.sw[j] = 1;
                break;
            }
        }
    }
    __syncthreads();
}
