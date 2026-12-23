// The g-factor of GRAPPA weights at every pixel; `gmap_cpu.rs` holds the same arithmetic.

#define GM_COILS 128

// a Psi a^H of the coil weights a.
__device__ double gm_form(const double2* a, const float2* psi, unsigned coils) {
    double total = 0;
    for (unsigned i = 0; i < coils; ++i) {
        double re = 0, im = 0;
        for (unsigned j = 0; j < coils; ++j) {
            double2 q = make_double2(psi[i * coils + j].x, psi[i * coils + j].y);
            re += q.x * a[j].x + q.y * a[j].y;
            im += q.y * a[j].x - q.x * a[j].y;
        }
        total += a[i].x * re - a[i].y * im;
    }
    return total;
}

extern "C" __global__ void gm_psi(const float2* given, float2* out, unsigned coils,
                                  unsigned items) {
    ULL e = SV_E;
    if (e >= coils * coils) return;
    SV_ITEMS(it, items) {
        float2 v = make_float2(e % (coils + 1) == 0 ? 1.f : 0.f, 0.f);
        out[(ULL)it * coils * coils + e] = given ? given[e] : v;
    }
}

extern "C" __global__ void gm_map(const float2* weights, unsigned long long per,
                                  const unsigned* start, const unsigned* sources, unsigned systems,
                                  unsigned coils, unsigned h, unsigned w, unsigned wh, unsigned ww,
                                  double fraction, unsigned lead, const float2* sens,
                                  const float2* psi, float2* out, unsigned first, unsigned items) {
    ULL e = SV_E;
    ULL hw = (ULL)h * w;
    if (e >= hw) return;
    int mh = (int)(e / w) - (int)(h / 2), mw = (int)(e % w) - (int)(w / 2);
    SV_ITEMS(it, items) {
        ULL item = first + it;
        const float2* s = sens + (item % lead) * coils * hw;
        // p: the sensitivities, the coil combination is conj(p).
        double2 p[GM_COILS], q[GM_COILS], a[GM_COILS];
        for (unsigned c = 0; c < coils; ++c) {
            float2 v = s[c * hw + e];
            p[c] = make_double2(v.x, v.y);
            q[c] = make_double2(v.x, -(double)v.y);
            a[c] = q[c];
        }
        const float2* own = weights + item * per;
        for (unsigned k = 0; k < systems; ++k) {
            unsigned from = start[k], n = start[k + 1] - from;
            const float2* w_k = own + (ULL)from * coils;
            // The columns of a tap follow each other, one per coil.
            for (unsigned i = 0; i < n; i += coils) {
                double2 shift = kc_shift(sources[from + i] / coils, wh, ww, mh, mw, h, w);
                for (unsigned j = i; j < i + coils; ++j) {
                    double2 added = kc_mul(kc_weighted(w_k, n, j, coils, p), shift);
                    double2& to = a[sources[from + j] % coils];
                    to.x += added.x;
                    to.y += added.y;
                }
            }
        }
        double got = gm_form(a, psi + item * coils * coils, coils);
        double full = gm_form(q, psi + item * coils * coils, coils);
        // No sensitivity: outside the object, 0 as in sense_unfold.
        float g = full <= 0 ? 0.f : got >= 0 ? (float)(sqrt(got / full) * fraction) : nanf("");
        out[item * hw + e] = make_float2(g, 0.f);
    }
}
