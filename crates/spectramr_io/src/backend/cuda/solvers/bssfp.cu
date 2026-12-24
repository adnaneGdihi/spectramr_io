// The arithmetic of `solvers/qmri/cpu_bssfp.rs`, `bssfp_planet.rs` and `bssfp_oracle.rs`. The table
// is cos q, sin q of the n increments less the first, 3 numbers of the inverse of their 2 x 2
// normal matrix, and the cosine and sine of the first.

#define BF_MAX 64
#define BF_NEWTON 60
#define BF_STEPS 1500

struct BfJob {
    unsigned n;
    double tr, te, angle, t1_min, t1_max, t2_min, t2_max, limit, spread, variance, power_min,
        change_min;
};
struct BfFound {
    double a, b;
    double2 turn;
};
struct BfSamples {
    double re[BF_MAX], im[BF_MAX];
    const double *cosq, *sinq, *rest;
};

__device__ __forceinline__ double2 bf_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 bf_conj(double2 a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ double bf_size2(double2 a) { return a.x * a.x + a.y * a.y; }
__device__ __forceinline__ double2 bf_over(double2 a, double2 b) {
    double k = 1.0 / bf_size2(b);
    double2 z = bf_mul(a, bf_conj(b));
    return make_double2(z.x * k, z.y * k);
}

// The model over its amplitude, and its derivatives after a, b and the phase.
__device__ __forceinline__ void bf_model(const BfFound& f, double c, double s, double2* o) {
    double u = f.turn.x * c + f.turn.y * s, v = f.turn.y * c - f.turn.x * s;
    double d = 1.0 / (1.0 - f.b * u);
    double2 m = make_double2((1.0 - f.a * u) * d, f.a * v * d);
    double by_b = u * d, by_turn = f.b * v * d;
    o[0] = m;
    o[1] = make_double2(-u * d, v * d);
    o[2] = make_double2(m.x * by_b, m.y * by_b);
    o[3] = make_double2(f.a * v * d - m.x * by_turn, f.a * u * d - m.y * by_turn);
}

__device__ double2 bf_spreads(const BfFound& f, const BfSamples& s, unsigned n, double e1,
                              double c) {
    double a = f.a, b = f.b, own[4][4];
    double2 cross[4], d[4];
    for (int j = 0; j < 4; j++) {
        cross[j] = make_double2(0.0, 0.0);
        for (int k = 0; k < 4; k++) own[j][k] = 0.0;
    }
    for (unsigned i = 0; i < n; i++) {
        bf_model(f, s.cosq[i], s.sinq[i], d);
        for (int j = 0; j < 4; j++) {
            cross[j].x += d[0].x * d[j].x + d[0].y * d[j].y;
            cross[j].y += d[0].x * d[j].y - d[0].y * d[j].x;
            for (int k = j; k < 4; k++) own[j][k] += d[j].x * d[k].x + d[j].y * d[k].y;
        }
    }
#define BF_FISHER(j, k) \
    (own[j][k] - (cross[j].x * cross[k].x + cross[j].y * cross[k].y) / own[0][0])
    double turn = BF_FISHER(3, 3), at = BF_FISHER(1, 3), bt = BF_FISHER(2, 3);
    double aa = BF_FISHER(1, 1) - at * at / turn, ab = BF_FISHER(1, 2) - at * bt / turn;
    double bb = BF_FISHER(2, 2) - bt * bt / turn;
    double det = aa * bb - ab * ab;
    double lower = a * (1.0 + c) - b * (c + a * a);
    double by_a = ((1.0 + c) - 2.0 * a * b * c - e1 * ((1.0 + c) - 2.0 * a * b)) / lower;
    double by_b = (e1 * (c + a * a) - (1.0 + a * a * c)) / lower;
    double t1 = 1.0 / (e1 * log(e1)), t2 = 1.0 / (a * log(a));
    return make_double2(
        t1 * t1 * (by_a * by_a * bb - 2.0 * by_a * by_b * ab + by_b * by_b * aa) / det,
        t2 * t2 * bb / det);
}

__device__ void bf_conic(const double* m, double* best) {
    double p = m[3] - m[2];
    double q = -(m[0] * m[5] - 4.0 * m[1] * m[4] - m[2] * m[2] + 4.0 * m[2] * m[3]) / 4.0;
    double det = m[0] * (m[3] * m[5] - m[4] * m[4]) - m[1] * (m[1] * m[5] - m[2] * m[4])
                 + m[2] * (m[1] * m[4] - m[2] * m[3]);
    double r = fmax(det, 0.0) / 4.0, l = (m[0] + 2.0 * m[2] + m[5]) / 4.0;
    for (int k = 0; k < BF_NEWTON; k++) {
        double step = (((l + p) * l + q) * l - r) / ((3.0 * l + 2.0 * p) * l + q);
        double next = fmax(l - step, 0.0);
        if (!(next < l)) break;
        l = next;
    }
    double rows[3][3] = {{m[0], m[1], m[2] - 2.0 * l},
                         {m[1], m[3] + l, m[4]},
                         {m[2] - 2.0 * l, m[4], m[5]}};
    double most = -1.0;
    best[0] = best[1] = best[2] = 0.0;
    for (int k = 0; k < 3; k++) {
        const double* u = rows[k == 2 ? 1 : 0];
        const double* w = rows[k == 0 ? 1 : 2];
        double x = u[1] * w[2] - u[2] * w[1], y = u[2] * w[0] - u[0] * w[2];
        double z = u[0] * w[1] - u[1] * w[0], size = x * x + y * y + z * z;
        if (size > most) {
            best[0] = x;
            best[1] = y;
            best[2] = z;
            most = size;
        }
    }
}

__device__ BfFound bf_ellipse(const BfSamples& s, unsigned n) {
    double w = 1.0 / n, mx = 0.0, my = 0.0, xx = 0.0, xy = 0.0, yy = 0.0;
    for (unsigned k = 0; k < n; k++) {
        mx += s.re[k];
        my += s.im[k];
    }
    mx *= w;
    my *= w;
    for (unsigned k = 0; k < n; k++) {
        double x = s.re[k] - mx, y = s.im[k] - my;
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    double l0 = sqrt(xx * w), l1 = xy * w / l0, l2 = sqrt(yy * w - l1 * l1);
    double f[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, g[4] = {0.0, 0.0, 0.0, 0.0};
    for (unsigned k = 0; k < n; k++) {
        double p = (s.re[k] - mx) / l0, q = (s.im[k] - my - l1 * p) / l2;
        double pp = p * p, pq = p * q, qq = q * q;
        f[0] += pp * pp;
        f[1] += pp * pq;
        f[2] += pp * qq;
        f[3] += pq * qq;
        f[4] += qq * qq;
        g[0] += pp * p;
        g[1] += pp * q;
        g[2] += pq * q;
        g[3] += qq * q;
    }
    for (int k = 0; k < 5; k++) f[k] *= w;
    for (int k = 0; k < 4; k++) g[k] *= w;
    double m[6] = {f[0] - g[0] * g[0] - g[1] * g[1] - 1.0, f[1] - g[0] * g[1] - g[1] * g[2],
                   f[2] - g[0] * g[2] - g[1] * g[3] - 1.0, f[2] - g[1] * g[1] - g[2] * g[2],
                   f[3] - g[1] * g[2] - g[2] * g[3],       f[4] - g[2] * g[2] - g[3] * g[3] - 1.0};
    double v[3];
    bf_conic(m, v);
    double e = -(g[0] * v[0] + g[1] * v[1] + g[2] * v[2]);
    double h = -(g[1] * v[0] + g[2] * v[1] + g[3] * v[2]);
    double det = 4.0 * v[0] * v[2] - v[1] * v[1];
    double p = (v[1] * h - 2.0 * v[2] * e) / det, q = (v[1] * e - 2.0 * v[0] * h) / det;
    double size = 4.0 * (v[0] + v[2] - 0.5 * (e * p + h * q)) / det;
    double sp = size * v[2], sc = -0.5 * size * v[1], sq = size * v[0];
    double cx = mx + l0 * p, cy = my + l1 * p + l2 * q;
    double sxx = l0 * l0 * sp, sxy = l0 * (l1 * sp + l2 * sc);
    double syy = l1 * l1 * sp + 2.0 * l1 * l2 * sc + l2 * l2 * sq;
    double gap = sqrt(0.25 * (sxx - syy) * (sxx - syy) + sxy * sxy);
    double major = 0.5 * (sxx + syy) + gap, minor = (sxx * syy - sxy * sxy) / major;
    double sin_, cos_;
    sincos(0.5 * atan2(-2.0 * sxy, syy - sxx), &sin_, &cos_);
    double along = cx * cos_ + cy * sin_, to = along < 0.0 ? -1.0 : 1.0;
    double ux = to * cos_, uy = to * sin_, x = along * to;
    double x2 = x * x, near = sqrt(minor), far = sqrt(major);
    BfFound o;
    o.b = (sqrt(x2 * minor - (x2 + major) * (minor - major)) - x * near) / (x2 + major);
    o.a = far / (x * sqrt(1.0 - o.b * o.b) + o.b * far);
    double most = x * (1.0 - o.b * o.b) / (1.0 - o.a * o.b), kc = 0.0, ks = 0.0;
    for (unsigned k = 0; k < n; k++) {
        double z = s.re[k] * ux + s.im[k] * uy;
        double turn = (most - z) / (o.a * most - o.b * z);
        kc += turn * s.cosq[k];
        ks += turn * s.sinq[k];
    }
    double c = s.rest[0] * kc + s.rest[1] * ks, d = s.rest[1] * kc + s.rest[2] * ks;
    double length = sqrt(c * c + d * d);
    o.turn = make_double2(c / length, d / length);
    return o;
}

// z^(n-2) and z^(n-1).
__device__ __forceinline__ void bf_powers(double2 z, unsigned n, double2* p, double2* q) {
    *p = make_double2(1.0, 0.0);
    for (unsigned k = 0; k + 2 < n; k++) *p = bf_mul(*p, z);
    *q = bf_mul(*p, z);
}

__device__ BfFound bf_modes(const BfSamples& s, unsigned n) {
    double2 low = make_double2(0.0, 0.0), zero = low, one = low;
    for (unsigned k = 0; k < n; k++) {
        double x = s.re[k], y = s.im[k], c = s.cosq[k], d = s.sinq[k];
        double xc = x * c, xd = x * d, yc = y * c, yd = y * d;
        zero = make_double2(zero.x + x, zero.y + y);
        one = make_double2(one.x + (xc - yd), one.y + (xd + yc));
        low = make_double2(low.x + (xc + yd), low.y + (yc - xd));
    }
    double2 first = bf_over(one, zero), last = bf_over(low, zero), z = first, p, q;
    bool reached = false;
    for (int i = 0; i < BF_STEPS; i++) {
        bf_powers(z, n, &p, &q);
        double k = (1.0 - bf_size2(z)) / (1.0 - bf_size2(q));
        double2 t = bf_mul(make_double2((last.x - q.x) * k, (last.y - q.y) * k), bf_conj(p));
        double2 next = make_double2(first.x - t.x, first.y - t.y);
        double step = bf_size2(make_double2(next.x - z.x, next.y - z.y));
        z = next;
        if (step < 1e-28) {
            reached = true;
            break;
        }
    }
    bf_powers(z, n, &p, &q);
    double2 qz = bf_mul(q, z), shared = bf_mul(low, bf_conj(q)), back = bf_mul(zero, q);
    double2 up = bf_mul(make_double2(zero.x - shared.x, zero.y - shared.y),
                        make_double2(1.0 - qz.x, -qz.y));
    double2 down = bf_mul(make_double2(low.x - back.x, low.y - back.y),
                          make_double2(1.0 - qz.x, qz.y));
    double r = reached ? sqrt(bf_size2(z)) : __longlong_as_double(0x7ff8000000000000LL);
    double x = sqrt(bf_size2(down) / bf_size2(up));
    BfFound o;
    o.a = (r + x) / (1.0 + x * r);
    o.b = 2.0 * r / (1.0 + r * r);
    o.turn = make_double2(z.x / r, z.y / r);
    return o;
}

// The planes t1, t2, m0, b0, t1_sd, t2_sd, residual, valid of one voxel.
__device__ void bf_report(const BfJob& j, const BfSamples& s, const BfFound& f, double b1,
                          float2* out, ULL hw) {
    unsigned n = j.n;
    double a = f.a, b = f.b, angle = j.angle * b1, sin_, c;
    sincos(angle, &sin_, &c);
    double mm = 0.0, re = 0.0, im = 0.0, power = 0.0, mx = 0.0, my = 0.0;
    double2 d4[4];
    for (unsigned k = 0; k < n; k++) {
        bf_model(f, s.cosq[k], s.sinq[k], d4);
        double2 m = d4[0];
        double x = s.re[k], y = s.im[k];
        mm += m.x * m.x + m.y * m.y;
        re += m.x * x + m.y * y;
        im += m.x * y - m.y * x;
        power += x * x + y * y;
        mx += x;
        my += y;
    }
    double change = power - (mx * mx + my * my) / n;
    double fitted = (re * re + im * im) / mm, size = fitted / mm;
    double left = fmax(power - fitted, 0.0);
    double e1 = (a * (1.0 + c) - b * (1.0 + a * a * c)) / (a * (1.0 + c) - b * (c + a * a));
    double t1 = -j.tr / log(e1), t2 = -j.tr / log(a);
    double d = 1.0 - e1 * c - a * a * (e1 - c);
    double m0 = sqrt(size) * d / ((1.0 - e1) * sin_) * exp(j.te / t2);
    double2 v = bf_spreads(f, s, n, e1, c);
    double v1 = v.x * j.variance / size, v2 = v.y * j.variance / size;
    bool ok = power > j.power_min && change > j.change_min && b1 > 0.0
              && angle < 3.14159265358979323846 && a > 0.0 && a < 1.0 && b > 0.0 && b < 1.0
              && e1 > 0.0 && e1 < 1.0 && t1 >= j.t1_min && t1 <= j.t1_max && t2 >= j.t2_min
              && t2 <= j.t2_max && t2 <= 2.0 * t1 && left <= j.limit * power + j.power_min
              && v1 >= 0.0 && v1 <= j.spread && v2 >= 0.0 && v2 <= j.spread;
    double cos_ = f.turn.x * s.rest[3] - f.turn.y * s.rest[4];
    double phase = atan2(f.turn.x * s.rest[4] + f.turn.y * s.rest[3], cos_);
    double value[7] = {t1,           t2,
                       m0,           phase * 1e3 / (6.28318530717958647693 * j.tr),
                       t1 * sqrt(v1), t2 * sqrt(v2),
                       sqrt(left)};
    for (int k = 0; k < 7; k++)
        out[k * hw] = make_float2(ok ? (float)value[k] : __int_as_float(0x7fc00000), 0.f);
    out[7 * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
}

extern "C" __global__ void bf_fit(const float2* y, const double* table, const float* b1_map,
                                  unsigned long long b1_len, float2* planes, unsigned solver,
                                  unsigned long long hw, unsigned n, double tr, double te,
                                  double angle, double t1_min, double t1_max, double t2_min,
                                  double t2_max, double limit, double spread, double variance,
                                  double power_min, double change_min, unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    BfJob j = {n,     tr,     te,       angle,     t1_min,    t1_max, t2_min, t2_max,
               limit, spread, variance, power_min, change_min};
    BfSamples s;
    s.cosq = table;
    s.sinq = table + n;
    s.rest = table + 2 * n;
    SV_ITEMS(it, items) {
        const float2* own = y + (ULL)it * n * hw + v;
        for (unsigned k = 0; k < n; k++) {
            s.re[k] = own[k * hw].x;
            s.im[k] = own[k * hw].y;
        }
        double b1 = b1_map ? b1_map[((ULL)it * hw + v) % b1_len] : 1.0;
        BfFound f = solver == 0 ? bf_ellipse(s, n) : bf_modes(s, n);
        bf_report(j, s, f, b1, planes + (ULL)it * 8 * hw + v, hw);
    }
}
