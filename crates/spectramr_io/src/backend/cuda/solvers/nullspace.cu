// PRUNO's kernels (`solvers/kspace/nullspace`): the calibration Gram in complex64, the projector
// onto its null vectors, and that projector summed over equal tap differences.

// a[item] = gram[first + item] in complex64.
extern "C" __global__ void ns_narrow(const double2* gram, float2* a, unsigned u, unsigned first,
                                     unsigned items) {
    ULL e = SV_E, n = (ULL)u * u;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        double2 v = gram[(first + it) * n + e];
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

// out[first + item][a][b] at centre - d = sum_{t - t' = d} p[(t, a), (t', b)]; `out` is zeroed
// outside the positions written here by the caller's launch of ns_clear.
extern "C" __global__ void ns_clear(float2* out, unsigned long long per, unsigned first,
                                    unsigned items) {
    ULL e = SV_E;
    if (e >= per) return;
    SV_ITEMS(it, items) out[(first + it) * per + e] = make_float2(0.f, 0.f);
}

extern "C" __global__ void ns_kernels(const float2* p, float2* out, unsigned coils, unsigned wh,
                                      unsigned ww, unsigned h, unsigned w, unsigned first,
                                      unsigned items) {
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
        float2* o = out + ((first + it) * (ULL)coils * coils + ab) * h * w + (ULL)i * w + j;
        *o = make_float2(re, im);
    }
}
