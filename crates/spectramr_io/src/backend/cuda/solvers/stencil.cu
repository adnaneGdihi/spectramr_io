// Kernels over arbitrary flat offsets (`solvers/kspace/stencil`). Offsets are two's complement, so
// a point plus an offset is taken modulo 2^32.

// a[j][r] = conj(y[origin_r + column_j]) of one item, as `kc_windows` lays it out.
extern "C" __global__ void st_windows(const float2* y, const unsigned* origins, unsigned rows,
                                      const unsigned* columns, unsigned u, double2* a) {
    ULL e = SV_E;
    if (e >= (ULL)u * rows) return;
    float2 v = y[origins[e % rows] + columns[e / rows]];
    a[e] = make_double2(v.x, -(double)v.y);
}

// out[outs_o + point_q] = sum_j W[o, j] y[point_q + column(source_j)], W of system which[q].
extern "C" __global__ void st_fill(const float2* y, unsigned long long n, const float2* weights,
                                   unsigned long long per, const unsigned* start,
                                   const unsigned* sources, const unsigned* columns,
                                   const unsigned* points, const unsigned* which, unsigned count,
                                   const unsigned* outs, unsigned nt, float2* out,
                                   unsigned long long into, unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)count * nt) return;
    unsigned q = (unsigned)(e / nt), o = (unsigned)(e % nt), s = which[q], p = points[q];
    unsigned from = start[s], size = start[s + 1] - from;
    SV_ITEMS(it, items) {
        ULL item = first + it;
        const float2* w = weights + item * per + (ULL)from * nt + (ULL)o * size;
        const float2* data = y + item * n;
        float re = 0.f, im = 0.f;
        for (unsigned j = 0; j < size; ++j) {
            float2 v = data[p + columns[sources[from + j]]];
            re += w[j].x * v.x - w[j].y * v.y;
            im += w[j].x * v.y + w[j].y * v.x;
        }
        out[item * into + (outs[o] + p)] = make_float2(re, im);
    }
}

// out[c] = conj(m_k) m_c over the coils and, last, a channel of ones.
extern "C" __global__ void st_cross(const float2* maps, unsigned leads, unsigned coils, unsigned k,
                                    unsigned long long hw, float2* out, unsigned items) {
    ULL e = SV_E, n = (coils + 1) * hw;
    if (e >= n) return;
    ULL p = e % hw, c = e / hw;
    SV_ITEMS(it, items) {
        const float2* m = maps + (it % leads) * coils * hw;
        float2 a = k == coils ? make_float2(1.f, 0.f) : m[k * hw + p];
        float2 b = c == coils ? make_float2(1.f, 0.f) : m[c * hw + p];
        out[it * n + e] = make_float2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
    }
}

// gram[a n + k, b n + c] = cross[c][lags[a, b]].
extern "C" __global__ void st_lags(const float2* cross, const unsigned* lags, unsigned n, unsigned k,
                                   unsigned taps, unsigned long long hw, double2* gram,
                                   unsigned items) {
    ULL e = SV_E, u = (ULL)n * taps;
    if (e >= u * taps) return;
    ULL a = e / u, column = e % u;
    ULL at = column % n * hw + lags[a * taps + column / n];
    SV_ITEMS(it, items) {
        float2 v = cross[it * n * hw + at];
        gram[it * u * u + (a * n + k) * u + column] = make_double2(v.x, v.y);
    }
}

// The coils and, last, their composite.
extern "C" __global__ void st_compose(const float2* y, unsigned coils, unsigned long long hw,
                                      unsigned centre, const float2* given, float2* out,
                                      unsigned items) {
    ULL e = SV_E, n = coils * hw;
    if (e >= n + hw) return;
    SV_ITEMS(it, items) {
        const float2* data = y + it * n;
        float2 v = make_float2(0.f, 0.f);
        if (e < n) {
            v = data[e];
        } else {
            for (unsigned c = 0; c < coils; ++c) {
                float2 t;
                if (given) {
                    t = given[it * coils + c];
                } else {
                    float2 z = data[c * hw + centre];
                    double size = sv_abs(z);
                    t = size > 0.0 ? make_float2((float)(z.x / size), -(float)(z.y / size))
                                   : make_float2(0.f, 0.f);
                }
                float2 z = data[c * hw + (e - n)];
                v.x += t.x * z.x - t.y * z.y;
                v.y += t.x * z.y + t.y * z.x;
            }
        }
        out[it * (n + hw) + e] = v;
    }
}

// out[at + c][p] = k y_c[p], times y_c[p + ahead] with `run` > 0, 0 beyond the run of `run` elements.
extern "C" __global__ void st_products(const float2* y, unsigned coils, unsigned long long hw,
                                       unsigned long long run, unsigned long long ahead, const double* s,
                                       double k, unsigned at, float2* out, unsigned long long per,
                                       unsigned items) {
    ULL e = SV_E, n = coils * hw;
    if (e >= n) return;
    ULL p = e % hw;
    SV_ITEMS(it, items) {
        double scale = sv_coef(s, k, it);
        float2 z = y[it * n + e];
        if (run) {
            float2 b = p % run + ahead < run ? y[it * n + e + ahead] : make_float2(0.f, 0.f);
            z = make_float2(z.x * b.x - z.y * b.y, z.x * b.y + z.y * b.x);
        }
        out[it * per + at * hw + e] = make_float2((float)(scale * z.x), (float)(scale * z.y));
    }
}
