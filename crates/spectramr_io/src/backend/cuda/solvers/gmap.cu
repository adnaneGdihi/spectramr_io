// The g-factor of GRAPPA weights at every pixel; `gmap_cpu.rs` holds the same arithmetic.

#define GM_COILS 128

// a Psi a^H of the coil weights a.
__device__ double gm_form(const float2* a, const float2* psi, unsigned coils) {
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
                                  unsigned acceleration, unsigned lead, const float2* sens,
                                  const float2* psi, float2* out, unsigned first, unsigned items) {
    ULL e = SV_E;
    ULL hw = (ULL)h * w;
    if (e >= hw) return;
    long long y = (long long)(e / w) - (long long)(h / 2);
    long long x = (long long)(e % w) - (long long)(w / 2);
    SV_ITEMS(it, items) {
        ULL item = first + it;
        const float2* s = sens + (item % lead) * coils * hw;
        float2 p[GM_COILS], a[GM_COILS];
        for (unsigned c = 0; c < coils; ++c) {
            float2 v = s[c * hw + e];
            p[c] = make_float2(v.x, -v.y);
            a[c] = p[c];
        }
        const float2* own = weights + item * per;
        for (unsigned k = 0; k < systems; ++k) {
            unsigned from = start[k], n = start[k + 1] - from;
            const float2* w_k = own + (ULL)from * coils;
            for (unsigned i = 0; i < n; ++i) {
                unsigned column = sources[from + i], tap = column / coils, source = column % coils;
                float2 v = make_float2(0.f, 0.f);
                for (unsigned t = 0; t < coils; ++t) {
                    float2 q = w_k[(ULL)t * n + i];
                    v.x += p[t].x * q.x - p[t].y * q.y;
                    v.y += p[t].x * q.y + p[t].y * q.x;
                }
                long long dy = (long long)(tap / ww) - (long long)(wh / 2);
                long long dx = (long long)(tap % ww) - (long long)(ww / 2);
                double turns = (double)((dy * y) % (long long)h) / h
                             + (double)((dx * x) % (long long)w) / w;
                double sn, cs;
                sincospi(-2.0 * turns, &sn, &cs);
                float2 f = make_float2((float)cs, (float)sn);
                a[source].x += v.x * f.x - v.y * f.y;
                a[source].y += v.x * f.y + v.y * f.x;
            }
        }
        double got = gm_form(a, psi + item * coils * coils, coils);
        double full = gm_form(p, psi + item * coils * coils, coils);
        float g = full > 0 && got >= 0 ? (float)(sqrt(got / full) / acceleration) : nanf("");
        out[item * hw + e] = make_float2(g, 0.f);
    }
}
