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

// Planes t2, m0, residual, valid of bSSFP magnitude series: the line S / sin a against S / tan a
// with E1 from the T1 map.
extern "C" __global__ void qm_despot2(const float2* y, const double* angles, const float* t1_map,
                                      unsigned long long t1_len, const float* b1_map,
                                      unsigned long long b1_len, float2* planes, unsigned e,
                                      unsigned long long hw, double tr, double t2_min,
                                      double t2_max, double limit, double power_min,
                                      unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * hw + v;
        double t1 = t1_map[at % t1_len];
        double b1 = b1_map ? b1_map[at % b1_len] : 1.0;
        double e1 = exp(-tr / t1);
        double s[64], sn[64], cs[64];
        double n0 = 0.0, n1 = 0.0, n2 = 0.0, n3 = 0.0, n4 = 0.0, power = 0.0;
        double largest = 0.0;
        for (unsigned k = 0; k < e; k++) {
            largest = fmax(largest, b1 * angles[k]);
            float2 z = y[((ULL)it * e + k) * hw + v];
            s[k] = sqrt((double)z.x * z.x + (double)z.y * z.y);
            sincos(b1 * angles[k], &sn[k], &cs[k]);
            double x = s[k] * cs[k] / sn[k], up = s[k] / sn[k];
            n0 += 1.0;
            n1 += x;
            n2 += x * x;
            n3 += up;
            n4 += x * up;
            power += s[k] * s[k];
        }
        double det = n0 * n2 - n1 * n1;
        double slope = (n0 * n4 - n1 * n3) / det;
        double c = (n3 - slope * n1) / n0;
        double e2 = (e1 - slope) / (1.0 - slope * e1);
        double t2 = -tr / log(e2);
        double r2 = 0.0;
        for (unsigned k = 0; k < e; k++) {
            double d = s[k] - c * sn[k] / (1.0 - slope * cs[k]);
            r2 += d * d;
        }
        bool ok = power > power_min && b1 > 0.0 && largest < 3.14159265358979323846 && t1 > 0.0 && e1 < 1.0 && det > 1e-12 * n0 * n2
                  && c > 0.0 && t2 >= t2_min && t2 <= t2_max && t2 <= t1 && r2 <= limit * power;
        float nan = __int_as_float(0x7fc00000);
        float2* o = planes + (ULL)it * 4 * hw + v;
        o[0] = make_float2(ok ? (float)t2 : nan, 0.f);
        o[hw] = make_float2(ok ? (float)(c * (1.0 - e1 * e2) / (1.0 - e1)) : nan, 0.f);
        o[2 * hw] = make_float2(ok ? (float)sqrt(r2) : nan, 0.f);
        o[3 * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
    }
}

// The Look-Locker model s_t = mss - (mss + m0) exp(-t r) of `look_locker.rs`: planes mss, m0, r per
// item. part 0 writes the series, 1 the Jacobian times x, 2 the decays the others read.
extern "C" __global__ void qm_ll_series(const float2* point, const float2* decay, const float2* x,
                                        const double* times, float2* out, unsigned part, unsigned t,
                                        unsigned long long hw, float rate_max, unsigned items) {
    ULL i = SV_E;
    if (i >= t * hw) return;
    ULL v = i % hw;
    float at = (float)times[i / hw];
    SV_ITEMS(it, items) {
        const float2* p = point + (ULL)it * 3 * hw + v;
        ULL o = (ULL)it * t * hw + i;
        if (part == 2u) {
            out[o] = make_float2(exp_f32(-at * fminf(fmaxf(p[2 * hw].x, 0.f), rate_max)), 0.f);
            continue;
        }
        float2 a = p[0], b = p[hw];
        float e = decay[o].x;
        float2 z;
        if (part == 0u) {
            z = make_float2(a.x - (a.x + b.x) * e, a.y - (a.y + b.y) * e);
        } else {
            const float2* d = x + (ULL)it * 3 * hw + v;
            float2 da = d[0], db = d[hw];
            float g = at * e * d[2 * hw].x;
            z = make_float2(da.x * (1.f - e) - db.x * e + (a.x + b.x) * g,
                            da.y * (1.f - e) - db.y * e + (a.y + b.y) * g);
        }
        out[o] = z;
    }
}

// J^H of the series g: three planes per item.
extern "C" __global__ void qm_ll_adjoint(const float2* point, const float2* decay, const float2* g,
                                         const double* times, float2* out, unsigned t,
                                         unsigned long long hw, float rate_max, unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        const float2* p = point + (ULL)it * 3 * hw + v;
        float2 a = p[0], b = p[hw];
        float2 da = make_float2(0.f, 0.f), db = make_float2(0.f, 0.f);
        float dr = 0.f;
        for (unsigned k = 0; k < t; k++) {
            ULL o = ((ULL)it * t + k) * hw + v;
            float2 s = g[o];
            float at = (float)times[k], e = decay[o].x;
            float2 slope = make_float2((a.x + b.x) * (at * e), (a.y + b.y) * (at * e));
            da.x += s.x * (1.f - e);
            da.y += s.y * (1.f - e);
            db.x -= s.x * e;
            db.y -= s.y * e;
            dr += slope.x * s.x + slope.y * s.y;
        }
        float2* o = out + (ULL)it * 3 * hw + v;
        o[0] = da;
        o[hw] = db;
        o[2 * hw] = make_float2(dr, 0.f);
    }
}

// Planes t1, m0, mss, valid at the answer; a voxel needs ||C||^2 sum_t |s_t|^2 above the noise's.
extern "C" __global__ void qm_ll_maps(const float2* point, const float2* maps, const double* times,
                                      const double* back_scale, const double* energy_min,
                                      float2* planes, unsigned t, unsigned long long hw,
                                      unsigned coils, unsigned map_items, unsigned map_frames,
                                      double t1_min, double t1_max, float rate_max,
                                      unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        const float2* p = point + (ULL)it * 3 * hw + v;
        float2 a = p[0], b = p[hw];
        double r = fminf(fmaxf(p[2 * hw].x, 0.f), rate_max);
        const float2* c = maps + (ULL)(it % map_items) * map_frames * coils * hw + v;
        double power = 0.0;
        for (unsigned k = 0; k < coils; k++) {
            float2 m = c[k * hw];
            power += (double)(m.x * m.x + m.y * m.y);
        }
        double ar = a.x, ai = a.y, br = b.x, bi = b.y, energy = 0.0;
        for (unsigned k = 0; k < t; k++) {
            double e = exp(-times[k] * r);
            double re = ar - (ar + br) * e, im = ai - (ai + bi) * e;
            energy += re * re + im * im;
        }
        double t1 = 1e3 * ((br * ar + bi * ai) / (ar * ar + ai * ai)) / r;
        bool ok = power * energy > energy_min[it] && r > 0.0 && r < (double)rate_max
                  && t1 >= t1_min && t1 <= t1_max;
        double k = back_scale[it];
        float nan = __int_as_float(0x7fc00000);
        float2 bad = make_float2(nan, nan);
        float2* o = planes + (ULL)it * 4 * hw + v;
        o[0] = ok ? make_float2((float)t1, 0.f) : bad;
        o[hw] = ok ? make_float2((float)(k * br), (float)(k * bi)) : bad;
        o[2 * hw] = ok ? make_float2((float)(k * ar), (float)(k * ai)) : bad;
        o[3 * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
    }
}
