// The multi-echo frequency search (`fit_spectral.rs`); the arithmetic of
// `solvers/fit/cpu_spectral.rs`. A thread solves one pixel.

#define SP_E 64
#define SP_KEEP 6
#define SP_QNAN __int_as_float(0x7fc00000)
#define SP_NAN make_float2(SP_QNAN, SP_QNAN)
#define SP_GOLD 0.6180339887498949
#define SP_TAU 6.283185307179586

__device__ double2 sp_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// conj(a) b
__device__ double2 sp_cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
}
__device__ double2 sp_add(double2 a, double2 b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ double2 sp_sub(double2 a, double2 b) { return make_double2(a.x - b.x, a.y - b.y); }
__device__ double sp_size2(double2 a) { return a.x * a.x + a.y * a.y; }
__device__ double2 sp_at(const double* v, unsigned long long i) {
    return make_double2(v[2 * i], v[2 * i + 1]);
}
__device__ double sp_wrap(double x, double half) {
    double m = fmod(x + half, 2.0 * half);
    if (m < 0.0) m += 2.0 * half;
    return m - half;
}

struct SpShape {
    unsigned e, coils, grid, k, rates, keep, refine, newton, fit_rate;
};

struct SpParts {
    const double *t, *rates, *rotors, *bases, *a;
    double half;
    __device__ SpParts(const SpShape& s, const double* table) {
        t = table;
        half = table[s.e];
        rates = table + s.e + 1;
        rotors = rates + s.rates;
        bases = rotors + 2ull * s.e * s.grid;
        a = bases + 2ull * s.e * s.rates * s.k;
    }
};

struct SpBest {
    double score;
    unsigned rate;
};

__device__ SpBest sp_profile(const SpShape& s, const SpParts& p, const float2* y, ULL stride,
                             const double2* rotor) {
    SpBest best = {-1.0, 0};
    for (unsigned r = 0; r < s.rates; r++) {
        double total = 0.0;
        for (unsigned c = 0; c < s.coils; c++) {
            for (unsigned k = 0; k < s.k; k++) {
                const double* q = p.bases + 2ull * s.e * (r * s.k + k);
                double2 d = make_double2(0.0, 0.0);
                for (unsigned j = 0; j < s.e; j++) {
                    float2 v = y[(j * (ULL)s.coils + c) * stride];
                    d = sp_add(d, sp_cmul(sp_at(q, j), sp_mul(rotor[j], make_double2(v.x, v.y))));
                }
                total += sp_size2(d);
            }
        }
        if (total > best.score) {
            best.score = total;
            best.rate = r;
        }
    }
    return best;
}

__device__ double sp_score(const SpShape& s, const SpParts& p, const float2* y, ULL stride,
                           double f) {
    double2 rotor[SP_E];
    for (unsigned j = 0; j < s.e; j++) {
        double sin_, cos_;
        sincos(-SP_TAU * f * p.t[j], &sin_, &cos_);
        rotor[j] = make_double2(cos_, sin_);
    }
    return sp_profile(s, p, y, stride, rotor).score;
}

struct SpList {
    double score[SP_KEEP];
    unsigned g[SP_KEEP], rate[SP_KEEP];
    unsigned len, keep;
    __device__ void offer(double v, unsigned at, unsigned r) {
        unsigned i = len;
        while (i > 0 && v > score[i - 1]) i--;
        if (i >= keep) return;
        unsigned end = len + 1 < keep ? len + 1 : keep;
        for (unsigned m = end - 1; m > i; m--) {
            score[m] = score[m - 1];
            g[m] = g[m - 1];
            rate[m] = rate[m - 1];
        }
        score[i] = v;
        g[i] = at;
        rate[i] = r;
        len = end;
    }
};

extern "C" __global__ void sp_search(const float2* y, const double* table, float2* out, unsigned e, unsigned coils, unsigned grid, unsigned k, unsigned rates,
                                     unsigned keep, unsigned refine, unsigned newton,
                                     unsigned fit_rate,
                                     unsigned long long hw, unsigned items) {
    SpShape s = {e, coils, grid, k, rates, keep, refine, newton, fit_rate};
    ULL px = SV_E;
    if (px >= hw) return;
    SpParts p(s, table);
    unsigned planes = 2 * s.keep + 1;
    SV_ITEMS(it, items) {
        const float2* data = y + it * (ULL)s.e * s.coils * hw + px;
        float2* o = out + it * (ULL)planes * hw + px;
        for (unsigned q = 0; q < planes; q++) o[q * hw] = SP_NAN;
        o[s.keep * hw] = make_float2(0.f, 0.f);
        double size = 0.0;
        for (unsigned c = 0; c < s.coils; c++)
            for (unsigned j = 0; j < s.e; j++) {
                float2 v = data[(j * (ULL)s.coils + c) * hw];
                size += sp_size2(make_double2(v.x, v.y));
            }
        if (!(size > 0.0)) continue;
        SpList best;
        best.len = 0;
        best.keep = s.keep;
        SpBest first = {0.0, 0}, second = {0.0, 0}, before = {0.0, 0}, here = {0.0, 0};
        SpBest top = {-1.0, 0};
        unsigned top_g = 0;
        double2 rotor[SP_E];
        for (unsigned g = 0; g < s.grid; g++) {
            for (unsigned j = 0; j < s.e; j++) rotor[j] = sp_at(p.rotors, (ULL)g * s.e + j);
            SpBest next = sp_profile(s, p, data, hw, rotor);
            if (next.score > top.score) {
                top = next;
                top_g = g;
            }
            if (g == 0) first = next;
            if (g == 1) second = next;
            if (g >= 2 && here.score > before.score && here.score >= next.score)
                best.offer(here.score, g - 1, here.rate);
            before = here;
            here = next;
        }
        if (here.score > before.score && here.score >= first.score)
            best.offer(here.score, s.grid - 1, here.rate);
        if (first.score > here.score && first.score >= second.score)
            best.offer(first.score, 0, first.rate);
        if (best.len == 0) best.offer(top.score, top_g, top.rate);
        double step = 2.0 * p.half / (double)s.grid;
        for (unsigned m = 0; m < best.len; m++) {
            double f = -p.half + step * (double)best.g[m];
            if (s.refine > 0) {
                double lo = f - step, hi = f + step;
                double a = hi - SP_GOLD * (hi - lo), b = lo + SP_GOLD * (hi - lo);
                double fa = sp_score(s, p, data, hw, a), fb = sp_score(s, p, data, hw, b);
                for (unsigned r = 0; r < s.refine; r++) {
                    if (fa > fb) {
                        hi = b;
                        b = a;
                        fb = fa;
                        a = hi - SP_GOLD * (hi - lo);
                        fa = sp_score(s, p, data, hw, a);
                    } else {
                        lo = a;
                        a = b;
                        fa = fb;
                        b = lo + SP_GOLD * (hi - lo);
                        fb = sp_score(s, p, data, hw, b);
                    }
                }
                f = sp_wrap(0.5 * (lo + hi), p.half);
            }
            o[m * hw] = make_float2((float)f, 0.f);
            o[(s.keep + 1 + m) * hw] = make_float2((float)best.rate[m], 0.f);
        }
        o[s.keep * hw] = make_float2(1.f, 0.f);
    }
}

extern "C" __global__ void sp_pick(const float2* cands, float2* out, unsigned keep,
                                   unsigned long long hw, unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    SV_ITEMS(it, items) {
        const float2* c = cands + it * (ULL)(2 * keep + 1) * hw + px;
        float2* o = out + it * 2ull * hw + px;
        o[0] = c[0];
        o[hw] = c[(keep + 1) * hw];
    }
}

extern "C" __global__ void sp_smooth(const float2* cands, const float2* cur, const double* table,
                                     float2* out, unsigned e, unsigned keep, unsigned h,
                                     unsigned w, unsigned items) {
    ULL px = SV_E, hw = (ULL)h * w;
    if (px >= hw) return;
    double half = table[e];
    SV_ITEMS(it, items) {
        const float2* c = cands + it * (ULL)(2 * keep + 1) * hw;
        const float2* now = cur + it * 2ull * hw;
        float2* o = out + it * 2ull * hw + px;
        o[0] = now[px];
        o[hw] = now[hw + px];
        double own = now[px].x;
        if (isnan(own)) continue;
        int y = (int)(px / w), x = (int)(px % w);
        double around[8];
        int n = 0;
        for (int i = max(y - 1, 0); i < min(y + 2, (int)h); i++) {
            for (int j = max(x - 1, 0); j < min(x + 2, (int)w); j++) {
                double other = now[(ULL)i * w + j].x;
                if ((i != y || j != x) && !isnan(other)) around[n++] = sp_wrap(other - own, half);
            }
        }
        if (n == 0) continue;
        for (int a = 1; a < n; a++) {
            double v = around[a];
            int b = a;
            for (; b > 0 && around[b - 1] > v; b--) around[b] = around[b - 1];
            around[b] = v;
        }
        double target = own + 0.5 * (around[(n - 1) / 2] + around[n / 2]);
        double best = 1.0 / 0.0;
        for (unsigned m = 0; m < keep; m++) {
            float2 f = c[m * hw + px];
            double far = fabs(sp_wrap(f.x - target, half));
            if (far < best) {
                best = far;
                o[0] = f;
                o[hw] = c[(keep + 1 + m) * hw + px];
            }
        }
    }
}
