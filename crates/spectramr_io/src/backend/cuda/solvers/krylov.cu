// The Krylov kernels: complex coefficients per item, Arnoldi's matrix and its least squares
// problem (`solvers/krylov/small.rs`). A complex number is a double2; a vector is (items, n).

#define KR_ONCE (blockIdx.x == 0 && threadIdx.x == 0)

__device__ __forceinline__ double2 kr_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 kr_conj(double2 a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ double kr_abs2(double2 a) { return a.x * a.x + a.y * a.y; }

// o = a b, or a / b; 0 where the gate is 0 or the value is not finite.
extern "C" __global__ void kr_ratio(const double2* a, const double2* b, const double* gate,
                                    double2* o, unsigned divide, unsigned items) {
    if (!KR_ONCE) return;
    SV_ITEMS(it, items) {
        double2 v = kr_mul(a[it], divide ? kr_conj(b[it]) : b[it]);
        if (divide) {
            double d = kr_abs2(b[it]);
            v = make_double2(v.x / d, v.y / d);
        }
        bool keep = gate[it] != 0.0 && isfinite(v.x) && isfinite(v.y);
        o[it] = keep ? v : make_double2(0.0, 0.0);
    }
}

// y = y + k c x, or y = x + c y when `turn`.
extern "C" __global__ void kr_axpy(const double2* c, double k, unsigned turn, const float2* x,
                                   float2* y, ULL n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float a = (float)(c[it].x * k), b = (float)(c[it].y * k);
        float2 u = x[it * n + e], v = y[it * n + e];
        float2 p = turn ? v : u, q = turn ? u : v;
        y[it * n + e] = make_float2(q.x + (a * p.x - b * p.y), q.y + (a * p.y + b * p.x));
    }
}

extern "C" __global__ void kr_clear(double* h, ULL n) {
    ULL e = SV_E;
    if (blockIdx.y == 0 && e < n) h[e] = 0.0;
}

// Column k - 1 of each H (m + 1 rows) += the k coefficients of the item; `norm2` when given goes
// below them as its root.
extern "C" __global__ void kr_column(const double2* coef, const double* norm2, double2* h,
                                     unsigned k, unsigned m, unsigned items) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    SV_ITEMS(it, items) {
        double2* c = h + ((ULL)it * m + (k - 1)) * (m + 1);
        for (unsigned j = 0; j < k; ++j) {
            c[j].x += coef[(ULL)it * k + j].x;
            c[j].y += coef[(ULL)it * k + j].y;
        }
        if (norm2) c[k] = make_double2(sqrt(norm2[it]), 0.0);
    }
}

// y = argmin ||beta e_1 - H y||, stored as (y, m + 1 numbers per item); see `small.rs::solve`.
extern "C" __global__ void kr_least(const double* norm2, const double* active, double2* hs,
                                    double2* ys, unsigned m, unsigned items) {
    if (!KR_ONCE) return;
    SV_ITEMS(it, items) {
        double2 *h = hs + (ULL)it * m * (m + 1), *y = ys + (ULL)it * (m + 1);
        for (unsigned j = 0; j <= m; ++j) y[j] = make_double2(0.0, 0.0);
        if (active[it] == 0.0) continue;
#define KR_H(row, col) h[(col) * (m + 1) + (row)]
        y[0].x = sqrt(norm2[it]);
        double top = 0.0;
        for (unsigned k = 0; k < m; ++k) {
            for (unsigned i = 0; i < k; ++i) {
                double2 a = KR_H(i, k), b = KR_H(i + 1, k), s = KR_H(i + 1, i);
                double c = KR_H(i + 2, i).x;
                double2 u = kr_mul(s, b), w = kr_mul(kr_conj(s), a);
                KR_H(i, k) = make_double2(a.x * c + u.x, a.y * c + u.y);
                KR_H(i + 1, k) = make_double2(b.x * c - w.x, b.y * c - w.y);
            }
            double2 a = KR_H(k, k);
            double b = KR_H(k + 1, k).x, size = sqrt(kr_abs2(a)), r = sqrt(kr_abs2(a) + b * b);
            double2 unit = size > 0.0 ? make_double2(a.x / size, a.y / size) : make_double2(1.0, 0.0);
            double c = r > 0.0 ? size / r : 1.0, t = r > 0.0 ? b / r : 0.0;
            double2 s = make_double2(unit.x * t, unit.y * t);
            KR_H(k, k) = make_double2(unit.x * r, unit.y * r);
            KR_H(k + 1, k) = s;
            if (k + 2 <= m) KR_H(k + 2, k) = make_double2(c, 0.0);
            top = r > top ? r : top;
            double2 g = y[k], w = kr_mul(kr_conj(s), g);
            y[k + 1] = make_double2(-w.x, -w.y);
            y[k] = make_double2(g.x * c, g.y * c);
        }
        for (unsigned k = m; k-- > 0;) {
            double2 g = y[k], d = KR_H(k, k);
            for (unsigned j = k + 1; j < m; ++j) {
                double2 u = kr_mul(KR_H(k, j), y[j]);
                g = make_double2(g.x - u.x, g.y - u.y);
            }
            double d2 = kr_abs2(d), least = 1e-14 * top;
            double2 v = kr_mul(g, kr_conj(d));
            y[k] = d2 > least * least ? make_double2(v.x / d2, v.y / d2) : make_double2(0.0, 0.0);
        }
#undef KR_H
    }
}

// x += sum_j y_j v_j over m vectors on the active items; y has m + 1 numbers per item.
extern "C" __global__ void kr_gather(const float2* basis, const double2* ys, const double* active,
                                     float2* x, ULL each, ULL n, unsigned m, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        if (active[it] == 0.0) continue;
        float2 u = x[it * n + e];
        for (unsigned j = 0; j < m; ++j) {
            float2 v = basis[it * each + j * n + e];
            double2 y = ys[(ULL)it * (m + 1) + j];
            float a = (float)y.x, b = (float)y.y;
            u.x += a * v.x - b * v.y;
            u.y += a * v.y + b * v.x;
        }
        x[it * n + e] = u;
    }
}
