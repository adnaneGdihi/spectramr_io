// The float64 complex arithmetic and the normal equations of one SENSE alias set, shared by the
// degradation's solve and the solver's (`coils/sense.rs` is the host's).

struct dc { double re, im; };
__device__ __forceinline__ dc dc_mk(double a, double b) { dc z; z.re = a; z.im = b; return z; }
__device__ __forceinline__ dc dc_add(dc a, dc b) {
    return dc_mk(__dadd_rn(a.re, b.re), __dadd_rn(a.im, b.im));
}
__device__ __forceinline__ dc dc_sub(dc a, dc b) {
    return dc_mk(__dsub_rn(a.re, b.re), __dsub_rn(a.im, b.im));
}
__device__ __forceinline__ dc dc_mul(dc a, dc b) {
    return dc_mk(__dsub_rn(__dmul_rn(a.re, b.re), __dmul_rn(a.im, b.im)),
                 __dadd_rn(__dmul_rn(a.re, b.im), __dmul_rn(a.im, b.re)));
}
__device__ __forceinline__ dc dc_conj(dc a) { return dc_mk(a.re, -a.im); }
__device__ __forceinline__ dc dc_div(dc a, dc b) {
    double n = __dadd_rn(__dmul_rn(b.re, b.re), __dmul_rn(b.im, b.im));
    return dc_mk(__ddiv_rn(__dadd_rn(__dmul_rn(a.re, b.re), __dmul_rn(a.im, b.im)), n),
                 __ddiv_rn(__dsub_rn(__dmul_rn(a.im, b.re), __dmul_rn(a.re, b.im)), n));
}
__device__ __forceinline__ long long sn_total(double v) {
    long long b = __double_as_longlong(v);
    return b ^ (long long)(((unsigned long long)(b >> 63)) >> 1);
}

// a (r x r) -> out = a^-1 by Gauss-Jordan; w is scratch.
__device__ int sn_inv(const dc* a, int r, dc* w, dc* out) {
    int bad = 0;
    for (int i = 0; i < r * r; ++i) { w[i] = a[i]; out[i] = dc_mk(0.0, 0.0); }
    for (int i = 0; i < r; ++i) out[i * r + i] = dc_mk(1.0, 0.0);
    for (int k = 0; k < r; ++k) {
        int p = k;
        long long best = sn_total(__dadd_rn(fabs(w[k * r + k].re), fabs(w[k * r + k].im)));
        for (int i = k + 1; i < r; ++i) {
            long long ki = sn_total(__dadd_rn(fabs(w[i * r + k].re), fabs(w[i * r + k].im)));
            if (ki >= best) { p = i; best = ki; }
        }
        dc pv = w[p * r + k];
        bad |= (pv.re == 0.0 && pv.im == 0.0) || isnan(pv.re) || isnan(pv.im);
        if (p != k) {
            for (int j = 0; j < r; ++j) {
                dc t = w[p * r + j]; w[p * r + j] = w[k * r + j]; w[k * r + j] = t;
                t = out[p * r + j]; out[p * r + j] = out[k * r + j]; out[k * r + j] = t;
            }
        }
        dc inv = dc_div(dc_mk(1.0, 0.0), w[k * r + k]);
        for (int j = 0; j < r; ++j) {
            w[k * r + j] = dc_mul(w[k * r + j], inv);
            out[k * r + j] = dc_mul(out[k * r + j], inv);
        }
        for (int i = 0; i < r; ++i) {
            if (i == k) continue;
            dc f = w[i * r + k];
            for (int j = 0; j < r; ++j) {
                dc wk = w[k * r + j], ok = out[k * r + j];
                w[i * r + j] = dc_sub(w[i * r + j], dc_mul(f, wk));
                out[i * r + j] = dc_sub(out[i * r + j], dc_mul(f, ok));
            }
        }
    }
    return bad;
}

// Psi^-1 v for a C-vector (the host's `weigh`; `psi` null is the identity).
__device__ void sn_weigh(const double* psi, const dc* v, int c, int stride, dc* out) {
    for (int i = 0; i < c; ++i) {
        if (!psi) { out[i * stride] = v[i * stride]; continue; }
        dc s = dc_mk(0.0, 0.0);
        for (int k = 0; k < c; ++k)
            s = dc_add(s, dc_mk(__dmul_rn(v[k * stride].re, psi[i * c + k]),
                                __dmul_rn(v[k * stride].im, psi[i * c + k])));
        out[i * stride] = s;
    }
}

// T = Psi^-1 E, A = E^H T, A_l = A + 1e-6 mean(Re diag A) I, ai = A_l^-1; e and t are C x R.
// Returns 1 on a singular A_l.
__device__ int sn_normal(const dc* e, const double* psi, int c, int r, dc* t, dc* a, dc* w, dc* ld,
                         dc* ai) {
    for (int j = 0; j < r; ++j) sn_weigh(psi, e + j, c, r, t + j);
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < r; ++j) {
            dc s = dc_mk(0.0, 0.0);
            for (int k = 0; k < c; ++k) s = dc_add(s, dc_mul(dc_conj(e[k * r + i]), t[k * r + j]));
            a[i * r + j] = s;
        }
    double tr = 0.0;
    for (int i = 0; i < r; ++i) tr = __dadd_rn(tr, a[i * r + i].re);
    double load = __ddiv_rn(__dmul_rn(1e-6, tr), (double)r);
    for (int i = 0; i < r * r; ++i) ld[i] = a[i];
    for (int i = 0; i < r; ++i) ld[i * r + i].re = __dadd_rn(ld[i * r + i].re, load);
    return sn_inv(ld, r, w, ai);
}

