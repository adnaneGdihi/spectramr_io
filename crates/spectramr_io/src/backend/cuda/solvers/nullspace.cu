// PRUNO's kernels (`solvers/kspace/nullspace`): the calibration Gram in complex64, the projector
// onto its null vectors, and that projector summed over equal tap differences.

// a[item] = gram[item] in complex64.
extern "C" __global__ void ns_narrow(const double2* gram, float2* a, unsigned u, unsigned items) {
    ULL e = SV_E, n = (ULL)u * u;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        double2 v = gram[it * n + e];
        a[it * n + e] = make_float2((float)v.x, (float)v.y);
    }
}

// p[a][b] = sum v[a][i] conj(v[b][i]) over the eigenvalues w[i] (ascending) under the limit; NaN
// for an item without one.
extern "C" __global__ void ns_projector(const float* w, const float2* v, float2* p, unsigned u,
                                        float rcond2, unsigned items) {
    ULL e = SV_E, n = (ULL)u * u;
    if (e >= n) return;
    unsigned a = (unsigned)(e / u), b = (unsigned)(e % u);
    SV_ITEMS(it, items) {
        float limit = rcond2 * fmaxf(w[it * (ULL)u + u - 1], 0.f);
        float re = 0.f, im = 0.f;
        unsigned found = 0;
        for (unsigned i = 0; i < u; i++) {
            float keep = w[it * (ULL)u + i] < limit ? 1.f : 0.f;
            float2 x = v[it * n + (ULL)a * u + i], y = v[it * n + (ULL)b * u + i];
            re += keep * (x.x * y.x + x.y * y.y);
            im += keep * (x.y * y.x - x.x * y.y);
            found += keep > 0.f;
        }
        p[it * n + e] = found ? make_float2(re, im) : make_float2(RT_NAN_F, RT_NAN_F);
    }
}

// out[item][a][b] at centre - d = sum_{t - t' = d} p[(t, a), (t', b)]; the caller zeroes `out`,
// whose other positions stay 0.
extern "C" __global__ void ns_kernels(const float2* p, float2* out, unsigned coils, unsigned wh,
                                      unsigned ww, unsigned h, unsigned w, unsigned items) {
    unsigned dh = 2 * wh - 1, dw = 2 * ww - 1, u = wh * ww * coils;
    ULL e = SV_E, n = (ULL)coils * coils * dh * dw;
    if (e >= n) return;
    unsigned q = (unsigned)(e % ((ULL)dh * dw)), ab = (unsigned)(e / ((ULL)dh * dw));
    int dy = (int)(q / dw) - (int)(wh - 1), dx = (int)(q % dw) - (int)(ww - 1);
    unsigned a = ab / coils, b = ab % coils;
    // A window wider than half the plane folds differences onto one position: sum them there.
    unsigned i = (unsigned)((int)(h / 2) - dy + 2 * (int)h) % h;
    unsigned j = (unsigned)((int)(w / 2) - dx + 2 * (int)w) % w;
    SV_ITEMS(it, items) {
        float re = 0.f, im = 0.f;
        for (int ty = 0; ty < (int)wh; ty++) {
            int sy = ty - dy;
            if (sy < 0 || sy >= (int)wh) continue;
            for (int tx = 0; tx < (int)ww; tx++) {
                int sx = tx - dx;
                if (sx < 0 || sx >= (int)ww) continue;
                float2 v = p[it * (ULL)u * u + (ULL)((ty * (int)ww + tx) * coils + a) * u +
                             (sy * (int)ww + sx) * coils + b];
                re += v.x;
                im += v.y;
            }
        }
        float2* o = out + (it * (ULL)coils * coils + ab) * h * w + (ULL)i * w + j;
        *o = make_float2(re, im);
    }
}

// gram[(t, a), (s, b)] = scale corr[b][a][centre + s - t], on top of gram with `add`.
extern "C" __global__ void ns_circulant(const float2* corr, double2* gram, double scale,
                                        unsigned add, unsigned coils, unsigned wh, unsigned ww,
                                        unsigned h, unsigned w, unsigned items) {
    ULL u = (ULL)wh * ww * coils, e = SV_E, n = u * u;
    if (e >= n) return;
    unsigned row = (unsigned)(e / u), col = (unsigned)(e % u);
    unsigned t = row / coils, a = row % coils, s = col / coils, b = col % coils;
    unsigned i = (h / 2 + h + s / ww - t / ww) % h, j = (w / 2 + w + s % ww - t % ww) % w;
    SV_ITEMS(it, items) {
        float2 v = corr[(it * (ULL)coils * coils + b * coils + a) * h * w + (ULL)i * w + j];
        double2* g = gram + it * n + e;
        double2 old = add ? *g : make_double2(0.0, 0.0);
        *g = make_double2(old.x + scale * v.x, old.y + scale * v.y);
    }
}

// d = (1 + max(w, 0) / (e top))^-q; 1 for an item without a largest eigenvalue.
extern "C" __global__ void ns_power(const double* w, const double* top, double* d, double e,
                                    double q, unsigned n, unsigned items) {
    ULL k = SV_E;
    if (k >= n) return;
    SV_ITEMS(it, items) {
        double unit = e * top[it], v = w[it * (ULL)n + k];
        d[it * (ULL)n + k] = unit == 0.0 ? 1.0 : pow(1.0 + (v > 0.0 ? v : v == v ? 0.0 : v) / unit, -q);
    }
}

// shifted = gram + unit I and root = sqrt(unit) I with unit = e top; both I where unit is 0.
extern "C" __global__ void ns_shift(const double2* gram, const double* top, double e, unsigned n,
                                    unsigned items, double2* shifted, double2* root) {
    ULL size = (ULL)n * n, x = SV_E;
    if (x >= size) return;
    double one = x / n == x % n ? 1.0 : 0.0;
    SV_ITEMS(it, items) {
        double unit = e * top[it];
        double2 g = gram[it * size + x];
        if (unit == 0.0) {
            g = make_double2(0.0, 0.0);
            unit = 1.0;
        }
        shifted[it * size + x] = make_double2(g.x + one * unit, g.y);
        root[it * size + x] = make_double2(one * sqrt(unit), 0.0);
    }
}
