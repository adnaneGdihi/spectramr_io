// The arithmetic of `solvers/qmri/cpu_dixon.rs`. The table is c1 (re, im), c2 (re, im), the gains
// of the two echoes and 1 / (2 pi dt).

__device__ __forceinline__ double2 dx_wide(float2 z, double gain) {
    return make_double2(z.x * gain, z.y * gain);
}
__device__ __forceinline__ double2 dx_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double dx_size2(double2 a) { return a.x * a.x + a.y * a.y; }
// a / |a|, 0 for 0.
__device__ __forceinline__ double2 dx_unit(double2 a) {
    double n = sqrt(dx_size2(a));
    double k = n > 0.0 ? 1.0 / n : 0.0;
    return make_double2(a.x * k, a.y * k);
}

// Both weighted phasors of a voxel, and the one closer to phase 0.
extern "C" __global__ void dx_phasors(const float2* y, const double* t, float2* both,
                                      float2* chosen, unsigned long long hw, double per_noise,
                                      unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        double2 s1 = dx_wide(y[(ULL)it * 2 * hw + v], t[4]);
        double2 s2 = dx_wide(y[((ULL)it * 2 + 1) * hw + v], t[5]);
        double p1 = dx_size2(s1), p2 = dx_size2(s2);
        double d1 = t[0] * t[0] + t[1] * t[1], d2 = t[2] * t[2] + t[3] * t[3];
        double q = 0.5 / (t[0] - t[2]);
        double z0 = (p1 - p2) * q, z1 = (d2 - d1) * q;
        double x0 = p1 - 2.0 * t[0] * z0, x1 = -d1 - 2.0 * t[0] * z1;
        double a = z1 * z1 - x1, b = 2.0 * z0 * z1 - x0, c = z0 * z0;
        double root = sqrt(fmax(b * b - 4.0 * a * c, 0.0));
        double2 cross = dx_mul(s2, make_double2(s1.x, -s1.y));
        double weight = fmin(sqrt(p1 * p2) * per_noise, 1e30);
        float2 found[2];
        for (int k = 0; k < 2; k++) {
            double f2 = fmax(((k ? -root : root) - b) / (2.0 * a), 0.0);
            double w2 = fmax(x0 + x1 * f2, 0.0);
            double w = sqrt(w2), f = sqrt(f2);
            double2 m1 = make_double2(w + f * t[0], f * t[1]);
            double2 m2 = make_double2(w + f * t[2], -(f * t[3]));
            double2 u = dx_unit(dx_mul(cross, dx_mul(m2, m1)));
            found[k] = make_float2((float)(weight * u.x), (float)(weight * u.y));
        }
        both[(ULL)it * 2 * hw + v] = found[0];
        both[((ULL)it * 2 + 1) * hw + v] = found[1];
        chosen[(ULL)it * hw + v] = found[0].x >= found[1].x ? found[0] : found[1];
    }
}

// Sums of x over 2 r + 1 pixels of each row, 0 outside it.
extern "C" __global__ void dx_row_sums(const float2* x, float2* out, unsigned h, unsigned w,
                                       unsigned r, unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    unsigned at = (unsigned)(v % w), from = at > r ? at - r : 0, to = min(at + r + 1, w);
    SV_ITEMS(it, items) {
        const float2* row = x + (ULL)it * hw + (v - at);
        double re = 0.0, im = 0.0;
        for (unsigned k = from; k < to; k++) {
            re += row[k].x;
            im += row[k].y;
        }
        out[(ULL)it * hw + v] = make_float2((float)re, (float)im);
    }
}

// The sum of the item's row sums over 2 r + 1 pixels of the column of v.
__device__ __forceinline__ double2 dx_column(const float2* rows, ULL v, unsigned h, unsigned w,
                                             unsigned r) {
    unsigned y = (unsigned)(v / w), at = (unsigned)(v % w);
    unsigned from = y > r ? y - r : 0, to = min(y + r + 1, h);
    double2 sum = make_double2(0.0, 0.0);
    for (unsigned k = from; k < to; k++) {
        float2 z = rows[(ULL)k * w + at];
        sum.x += z.x;
        sum.y += z.y;
    }
    return sum;
}

// Each voxel's phasor closest to the sum of its window.
extern "C" __global__ void dx_choose(const float2* both, const float2* rows, float2* chosen,
                                     unsigned h, unsigned w, unsigned r, unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        double2 g = dx_column(rows + (ULL)it * hw, v, h, w, r);
        float2 a = both[(ULL)it * 2 * hw + v], b = both[((ULL)it * 2 + 1) * hw + v];
        bool first = a.x * g.x + a.y * g.y >= b.x * g.x + b.y * g.y;
        chosen[(ULL)it * hw + v] = first ? a : b;
    }
}

// Planes water, fat, fat_fraction, b0, valid.
extern "C" __global__ void dx_separate(const float2* y, const float2* chosen, const float2* rows,
                                       const double* t, float2* planes, unsigned h, unsigned w,
                                       unsigned r, double power_min, double limit,
                                       unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    double gain = fmax(t[4], t[5]);
    SV_ITEMS(it, items) {
        float2 y1 = y[(ULL)it * 2 * hw + v], y2 = y[((ULL)it * 2 + 1) * hw + v];
        double raw = dx_size2(dx_wide(y1, 1.0)) + dx_size2(dx_wide(y2, 1.0));
        double2 s1 = dx_wide(y1, t[4]), s2 = dx_wide(y2, t[5]);
        double2 near = dx_column(rows + (ULL)it * hw, v, h, w, r), g = dx_unit(near);
        double2 back = dx_mul(s2, make_double2(g.x, -g.y));
        double2 d = make_double2(t[2] - t[0], t[3] - t[1]);
        double k = 1.0 / dx_size2(d);
        double2 fat = dx_mul(make_double2(back.x - s1.x, back.y - s1.y),
                             make_double2(d.x * k, -d.y * k));
        double2 turned = dx_mul(make_double2(t[0], t[1]), fat);
        double2 water = make_double2(s1.x - turned.x, s1.y - turned.y);
        double2 own = dx_unit(dx_wide(chosen[(ULL)it * hw + v], 1.0));
        double p1 = dx_size2(s1), p2 = dx_size2(s2);
        double off = fmin(p1, p2) * dx_size2(make_double2(own.x - g.x, own.y - g.y));
        bool ok = raw > power_min && dx_size2(near) > 0.0
                  && off <= limit * 0.5 * (p1 + p2) + power_min * (gain * gain);
        double a = sqrt(dx_size2(water)), f = sqrt(dx_size2(fat));
        float nan = __int_as_float(0x7fc00000);
        float2* o = planes + (ULL)it * 5 * hw + v;
        o[0] = ok ? make_float2((float)water.x, (float)water.y) : make_float2(nan, nan);
        o[hw] = ok ? make_float2((float)fat.x, (float)fat.y) : make_float2(nan, nan);
        o[2 * hw] = make_float2(ok ? (float)(f / (a + f)) : nan, 0.f);
        o[3 * hw] = make_float2(ok ? (float)(atan2(g.y, g.x) * t[6]) : nan, 0.f);
        o[4 * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
    }
}
