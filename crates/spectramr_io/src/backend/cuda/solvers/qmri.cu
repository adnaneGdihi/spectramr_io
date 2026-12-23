// The arithmetic of `solvers/qmri/cpu.rs`.

// x[item, e, v] = m0[v] D[n[v], e] from the planes n, m0, _, valid, _ of a match.
extern "C" __global__ void qm_synthesize(const float2* d, const float2* planes, float2* x,
                                         unsigned t, unsigned long long hw, unsigned items) {
    ULL i = SV_E;
    if (i >= t * hw) return;
    ULL v = i % hw, e = i / hw;
    SV_ITEMS(it, items) {
        const float2* p = planes + (ULL)it * 5 * hw + v;
        float2 m = p[hw], out = make_float2(0.f, 0.f);
        if (p[3 * hw].x > 0.f) {
            float2 a = d[(ULL)p[0].x * t + e];
            out = make_float2(m.x * a.x - m.y * a.y, m.x * a.y + m.y * a.x);
        }
        x[(ULL)it * t * hw + i] = out;
    }
}

// Planes q params, m0, match, valid, kept: a voxel keeps valid only above the energy of noise and
// with a match above that of noise; a NaN fails both.
extern "C" __global__ void qm_detect(const float2* x, const float2* z, const float2* maps,
                                     const double* energy_min, float2* planes, unsigned t,
                                     unsigned long long hw, unsigned coils, unsigned map_items,
                                     unsigned map_frames, unsigned q, double match_min,
                                     unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        double energy = 0.0, re = 0.0, im = 0.0, xx = 0.0, zz = 0.0;
        for (unsigned e = 0; e < t; e++) {
            ULL at = ((ULL)it * t + e) * hw + v;
            double a = x[at].x, b = x[at].y, c = z[at].x, d = z[at].y;
            double own = a * a + b * b, power = 1.0;
            if (maps) {
                ULL lead = (ULL)(it % map_items) * map_frames + e % map_frames;
                const float2* s = maps + lead * coils * hw + v;
                float sum = 0.f;
                for (unsigned k = 0; k < coils; k++) {
                    float2 m = s[k * hw];
                    sum += m.x * m.x + m.y * m.y;
                }
                power = sum;
            }
            energy += power * own;
            xx += own;
            zz += c * c + d * d;
            re += a * c + b * d;
            im += a * d - b * c;
        }
        double c = sqrt(re * re + im * im) / sqrt(xx * zz);
        float2* o = planes + (ULL)it * (q + 4) * hw + v;
        bool ok = energy > energy_min[it] && c >= match_min && o[(q + 2) * hw].x > 0.f;
        float nan = __int_as_float(0x7fc00000);
        o[(q + 1) * hw] = make_float2((float)c, 0.f);
        o[(q + 2) * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
        if (!ok)
            for (unsigned p = 0; p < q + 1; p++) o[p * hw] = make_float2(nan, nan);
    }
}

// Planes b1, flip angle (degrees), valid of two magnitude images; n = TR2 / TR1, 0 for the
// double angle.
extern "C" __global__ void qm_flip_angle(const float2* y, float2* planes, unsigned long long hw,
                                         double n, double nominal, double power_min,
                                         unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        float2 a = y[(ULL)it * 2 * hw + v], b = y[((ULL)it * 2 + 1) * hw + v];
        double s1 = sqrt((double)a.x * a.x + (double)a.y * a.y);
        double s2 = sqrt((double)b.x * b.x + (double)b.y * b.y);
        double c = n == 0.0 ? s2 / (2.0 * s1) : (s2 / s1 * n - 1.0) / (n - s2 / s1);
        double re = (double)a.x * b.x + (double)a.y * b.y;
        bool flipped = re < 0.0 && re * re > power_min * (s1 * s1 + s2 * s2);
        bool ok = s1 * s1 > power_min && s2 <= (n == 0.0 ? 2.0 * s1 : s1) && !flipped;
        double degrees = acos(fmin(fmax(c, -1.0), 1.0)) * 57.295779513082320877;
        float nan = __int_as_float(0x7fc00000);
        float2* o = planes + (ULL)it * 3 * hw + v;
        o[0] = make_float2(ok ? (float)(degrees / nominal) : nan, 0.f);
        o[hw] = make_float2(ok ? (float)degrees : nan, 0.f);
        o[2 * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
    }
}

// Planes t1, uni, valid of complex image pairs, t1 from the table [uni descending; n][t1; n],
// n a power of two.
extern "C" __global__ void qm_lookup_uni(const float2* y, const double* table, float2* planes,
                                         unsigned long long hw, unsigned n, double power_min,
                                         unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    const double* t1 = table + n;
    SV_ITEMS(it, items) {
        float2 a = y[(ULL)it * 2 * hw + v], b = y[((ULL)it * 2 + 1) * hw + v];
        double power = (double)a.x * a.x + (double)a.y * a.y + (double)b.x * b.x
                       + (double)b.y * b.y;
        double u = ((double)a.x * b.x + (double)a.y * b.y) / power;
        bool ok = power > power_min && u < table[0] && u > table[n - 1];
        unsigned at = 0;
        for (unsigned step = n / 2; step > 0; step /= 2)
            if (table[at + step] > u) at += step;
        unsigned next = at + 1 < n ? at + 1 : n - 1;
        double w = (table[at] - u) / (table[at] - table[next]);
        double found = t1[at] + w * (t1[next] - t1[at]);
        float2* o = planes + (ULL)it * 3 * hw + v;
        o[0] = make_float2(ok ? (float)found : __int_as_float(0x7fc00000), 0.f);
        o[hw] = make_float2((float)u, 0.f);
        o[2 * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
    }
}
