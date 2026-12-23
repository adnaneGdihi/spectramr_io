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
        o[(q + 1) * hw] = make_float2(ok ? (float)c : nan, 0.f);
        o[(q + 2) * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
        if (!ok)
            for (unsigned p = 0; p < q + 1; p++) o[p * hw] = make_float2(nan, nan);
    }
}
