// The kernels of `solvers/qmri/smooth.rs`; `solvers/qmri/cpu_smooth.rs` holds the same arithmetic.
// The table is that of `Echoes::table_len`; a lag plane is `(items, pairs, h, w)`.

#define IS_ONE 4294967296.0
#define IS_PAIRS 120

__device__ __forceinline__ bool is_inside(const float2* y, unsigned e, ULL hw, unsigned it, ULL v,
                                          double power_min) {
    double p = 0.0;
    for (unsigned k = 0; k < e; k++) {
        float2 z = y[((ULL)it * e + k) * hw + v];
        p += (double)z.x * z.x + (double)z.y * z.y;
    }
    return p > power_min && p < RT_INF_D;
}

extern "C" __global__ void is_lags(const float2* y, const double* table, const double* unit,
                                   float2* g, float2* field, double* trust, unsigned e,
                                   unsigned pairs, unsigned long long hw, double power_min,
                                   unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    const double* p = table + 1 + 2 * pairs;
    SV_ITEMS(it, items) {
        bool in = is_inside(y, e, hw, it, v, power_min);
        field[(ULL)it * hw + v] = make_float2(0.f, in ? 1.f : 0.f);
        trust[(ULL)it * hw + v] = in ? 1.0 : 0.0;
        double2 sums[IS_PAIRS];
        for (unsigned l = 0; l < pairs; l++) sums[l] = make_double2(0.0, 0.0);
        double k = unit[it] > 0.0 ? 1.0 / unit[it] : 0.0;
        const float2* s = y + (ULL)it * e * hw + v;
        for (unsigned n = 0; in && n < pairs; n++) {
            const double* q = p + 5 * n;
            float2 fa = s[(ULL)q[0] * hw], fb = s[(ULL)q[1] * hw];
            double2 a = make_double2(fa.x * k, fa.y * k), b = make_double2(fb.x * k, fb.y * k);
            double2 c = make_double2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
            unsigned l = (unsigned)q[2];
            sums[l].x += c.x * q[3] - c.y * q[4];
            sums[l].y += c.x * q[4] + c.y * q[3];
        }
        for (unsigned l = 0; l < pairs; l++)
            g[((ULL)it * pairs + l) * hw + v] = make_float2((float)sums[l].x, (float)sums[l].y);
    }
}

// What the voxels of a tree gain at `f`, less what they pay to lie away from 0, at its root.
extern "C" __global__ void is_votes(const float2* g, const double* table, const uint2* forest,
                                    const float2* field, long long* votes, unsigned pairs,
                                    unsigned long long hw, double f, double pay, unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    unsigned count = (unsigned)table[0];
    double2 turns[IS_PAIRS];
    for (unsigned l = 0; l < count; l++) sincos(table[1 + 2 * l] * f, &turns[l].y, &turns[l].x);
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * hw;
        if (field[at + v].y == 0.f) continue;
        double sum = 0.0;
        for (unsigned l = 0; l < count; l++) {
            float2 z = g[((ULL)it * pairs + l) * hw + v];
            double a = z.x, b = z.y;
            sum += (a * turns[l].x - b * turns[l].y - pay * sqrt(a * a + b * b)) * table[2 + 2 * l];
        }
        atomicAdd((ULL*)votes + at + forest[at + v].x, (ULL)llrint(sum * IS_ONE));
    }
}

// The best votes so far of every root and their frequency; the votes back to 0. `field` keeps the
// frequency of the roots in its real part until `is_spread`.
extern "C" __global__ void is_keep(long long* votes, long long* best, float2* field, double f,
                                   unsigned first, unsigned long long hw, unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * hw + v;
        if (first || votes[at] > best[at]) {
            best[at] = votes[at];
            field[at].x = (float)f;
        }
        votes[at] = 0;
    }
}

extern "C" __global__ void is_spread(const uint2* forest, const float2* best, float2* field,
                                     unsigned long long hw, unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * hw;
        float2 z = field[at + v];
        z.x = z.y != 0.f ? best[at + forest[at + v].x].x : 0.f;
        field[at + v] = z;
    }
}

extern "C" __global__ void is_surrogate(unsigned part, const float2* g, const double* table,
                                        const float2* field, float2* curve, float2* rhs, double lam,
                                        unsigned pairs, unsigned h, unsigned w, unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    unsigned count = (unsigned)table[0], r = (unsigned)(v / w), x = (unsigned)(v % w);
    SV_ITEMS(it, items) {
        const float2* fi = field + (ULL)it * hw;
        float2 c = make_float2(0.f, 0.f), o = c;
        if (fi[v].y != 0.f) {
            double f = fi[v].x, bend = 0.0, slope = 0.0, value = 0.0;
            for (unsigned l = 0; l < count; l++) {
                double wl = table[1 + 2 * l], sn, cs;
                float2 z = g[((ULL)it * pairs + l) * hw + v];
                sincos(wl * f, &sn, &cs);
                double a = z.x, b = z.y;
                double re = a * cs - b * sn, im = a * sn + b * cs;
                double angle = atan2(im, re);
                bend += fabs(angle) > 1e-8 ? im / angle : re;
                slope += im / wl;
                value += (sqrt(a * a + b * b) - re) / (wl * wl);
            }
            double near = 0.0, pull = 0.0, bent = 0.0;
            for (int k = 0; k < 4; k++) {
                if (k == 0 ? r == 0 : k == 1 ? x == 0 : k == 2 ? x + 1 >= w : r + 1 >= h) continue;
                ULL u = k == 0 ? v - w : k == 1 ? v - 1 : k == 2 ? v + 1 : v + w;
                double there = fi[u].y, step = there * (f - fi[u].x);
                near += there;
                pull += step;
                bent += step * step;
            }
            double whole = bend + lam * near;
            double scale = whole > 0.0 ? 1.0 / sqrt(whole) : 0.0;
            c = make_float2((float)bend, (float)scale);
            o.x = (float)(part ? value + 0.25 * lam * bent : -scale * (slope + lam * pull));
        }
        curve[(ULL)it * hw + v] = c;
        rhs[(ULL)it * hw + v] = o;
    }
}

extern "C" __global__ void is_curvature(const float2* curve, const float2* x, float2* out, float lam,
                                        unsigned h, unsigned w, unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    unsigned r = (unsigned)(v / w), q = (unsigned)(v % w);
    SV_ITEMS(it, items) {
        const float2 *c = curve + (ULL)it * hw, *z = x + (ULL)it * hw;
        float s = c[v].y, own = s * z[v].x, sum = c[v].x * s * z[v].x;
        // Up, down, left, right, as the rows of the host.
        for (int k = 0; s > 0.f && k < 4; k++) {
            if (k == 0 ? r == 0 : k == 1 ? r + 1 >= h : k == 2 ? q == 0 : q + 1 >= w) continue;
            ULL u = k == 0 ? v - w : k == 1 ? v + w : k == 2 ? v - 1 : v + 1;
            if (c[u].y > 0.f) sum += lam * (own - c[u].y * z[u].x);
        }
        out[(ULL)it * hw + v] = make_float2(sum * s, 0.f);
    }
}

extern "C" __global__ void is_advance(const float2* curve, const float2* x, float2* field,
                                      unsigned long long n, unsigned items) {
    ULL v = SV_E;
    if (v >= n) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * n + v;
        field[at].x += curve[at].y * x[at].x;
    }
}

extern "C" __global__ void is_guess(const float2* field, float2* start, unsigned long long hw,
                                    unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        float2 f = field[(ULL)it * hw + v];
        start[(ULL)it * 2 * hw + v] = make_float2(f.y != 0.f ? f.x : RT_NAN_F, 0.f);
        start[((ULL)it * 2 + 1) * hw + v] = make_float2(0.f, 0.f);
    }
}

// The maps are water, fat, fraction, f, R2* and valid; `a` is the fat modulation at the echoes `t`.
extern "C" __global__ void is_settle(const float2* y, const float2* start, float2* maps,
                                     const double* t, const double* a, float2* out, double reach,
                                     double fastest, unsigned e, unsigned long long hw,
                                     unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        float2* m = maps + (ULL)it * 6 * hw + v;
        float2 w = m[0], f = m[hw];
        double field = m[3 * hw].x, rate = m[4 * hw].x;
        double moved = fabs(field - start[(ULL)it * 2 * hw + v].x);
        bool ok = m[5 * hw].x == 1.f && moved <= reach && rate <= fastest;
        double left = ok ? 0.0 : RT_NAN_D;
        for (unsigned k = 0; k < e; k++) {
            double re = w.x + (f.x * a[2 * k] - f.y * a[2 * k + 1]);
            double im = w.y + (f.x * a[2 * k + 1] + f.y * a[2 * k]), sn, cs;
            double decay = exp(-1e3 * rate * t[k]);
            sincos(2.0 * RT_PI_D * field * t[k], &sn, &cs);
            sn *= decay, cs *= decay;
            float2 z = y[((ULL)it * e + k) * hw + v];
            double dx = z.x - (re * cs - im * sn), dy = z.y - (re * sn + im * cs);
            left += dx * dx + dy * dy;
        }
        float root = (float)sqrt(left);
        out[(ULL)it * hw + v] = make_float2(root, 0.f);
        if (isnan(root)) {
            for (unsigned k = 0; k < 5; k++) m[k * hw] = make_float2(RT_NAN_F, RT_NAN_F);
            m[5 * hw] = make_float2(0.f, 0.f);
        }
    }
}
