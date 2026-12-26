// `ct_formula`: the arithmetic of `solvers/contrast/cpu.rs`. A thread solves one pixel.

#define CT_QNAN __int_as_float(0x7fc00000)

__device__ double ct_at(double x, const double* offsets, unsigned n, const float2* y, ULL hw,
                        const double* index, double s0) {
    if (!(x >= offsets[0] && x <= offsets[n - 1])) return CT_QNAN;
    unsigned lo = 0, hi = n;  // the first offset above x, as partition_point
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (offsets[mid] <= x) lo = mid + 1;
        else hi = mid;
    }
    unsigned j = min(max(lo, 1u), n - 1);
    double t = (x - offsets[j - 1]) / (offsets[j] - offsets[j - 1]);
    double a = (double)y[(ULL)index[j - 1] * hw].x / s0, b = (double)y[(ULL)index[j] * hw].x / s0;
    return a * (1.0 - t) + b * t;
}

extern "C" __global__ void ct_formula(const float2* y, const double* table, const float* aux,
                                      unsigned long long aux_len, float2* out, unsigned e,
                                      unsigned coils, unsigned long long hw, unsigned rule,
                                      double scale, unsigned per_voxel, unsigned magnitude,
                                      unsigned planes,
                                      unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    SV_ITEMS(it, items) {
        const float2* s = y + it * (ULL)e * coils * hw + px;
        float2* o = out + it * (ULL)planes * hw + px;
        double at = aux ? aux[(it * hw) % aux_len + px] : 1.0;
        unsigned last = planes - 1;
        for (unsigned q = 0; q < last; q++) o[q * hw] = make_float2(CT_QNAN, CT_QNAN);
        o[last * hw] = make_float2(0.f, 0.f);
        bool ok = false;
        if (rule == 0u) {
            double num = 0.0, den = per_voxel ? at : 0.0;
            for (unsigned k = 0; k < e; k++) {
                double v = magnitude ? hypot((double)s[k * hw].x, (double)s[k * hw].y) : s[k * hw].x;
                num += table[k] * v;
                if (!per_voxel) den += table[e + k] * v;
            }
            double v = scale * num / den;
            ok = den > 0.0 && isfinite(v);
            if (ok) o[0] = make_float2((float)v, 0.f);
        } else if (rule == 1u) {
            const double* tr = table + 3;
            double a_pd = table[0] * at, a_t1 = table[1] * at, a_mt = table[2] * at;
            double s_pd = hypot((double)s[0].x, (double)s[0].y);
            double s_t1 = hypot((double)s[hw].x, (double)s[hw].y);
            double s_mt = hypot((double)s[2 * hw].x, (double)s[2 * hw].y);
            double r1 = 0.5 * (s_t1 * a_t1 / tr[1] - s_pd * a_pd / tr[0]) /
                        (s_pd / a_pd - s_t1 / a_t1);
            double amp = s_pd * s_t1 * (tr[0] * a_t1 / a_pd - tr[1] * a_pd / a_t1) /
                         (s_t1 * tr[0] * a_t1 - s_pd * tr[1] * a_pd);
            double delta = (amp * a_mt / s_mt - 1.0) * r1 * tr[2] - 0.5 * a_mt * a_mt;
            ok = r1 > 0.0 && amp > 0.0 && isfinite(delta + r1 + amp);
            if (ok) {
                o[0] = make_float2((float)(100.0 * delta), 0.f);
                o[hw] = make_float2((float)r1, 0.f);
                o[2 * hw] = make_float2((float)amp, 0.f);
            }
        } else if (rule == 2u) {
            double sum = 0.0;
            ok = true;
            o[0] = make_float2(0.f, 0.f);
            for (unsigned k = 1; k < e; k++) {
                double re = 0.0, im = 0.0;
                for (unsigned c = 0; c < coils; c++) {
                    float2 p = s[((ULL)(k - 1) * coils + c) * hw], q = s[((ULL)k * coils + c) * hw];
                    double pr = p.x, pi = p.y, qr = q.x, qi = q.y;
                    re += qr * pr + qi * pi;
                    im += qi * pr - qr * pi;
                }
                ok = ok && (re != 0.0 || im != 0.0);
                sum += atan2(im, re);
                o[k * hw] = make_float2((float)(scale * sum), 0.f);
            }
            if (!ok)
                for (unsigned q = 0; q < last; q++) o[q * hw] = make_float2(CT_QNAN, CT_QNAN);
        } else {
            unsigned n0 = (unsigned)table[0], n = (unsigned)table[1];
            const double *i0 = table + 2, *index = i0 + n0, *offsets = index + n;
            double d0 = offsets[n], s0 = 0.0;
            for (unsigned k = 0; k < n0; k++) s0 += s[(ULL)i0[k] * hw].x;
            s0 /= n0;
            double p = ct_at(at + d0, offsets, n, s, hw, index, s0);
            double q = ct_at(at - d0, offsets, n, s, hw, index, s0);
            ok = s0 > 0.0 && isfinite(p + q);
            if (ok) {
                o[0] = make_float2((float)(q - p), 0.f);
                o[hw] = make_float2((float)p, 0.f);
                o[2 * hw] = make_float2((float)q, 0.f);
            }
        }
        if (ok) o[last * hw] = make_float2(1.f, 0.f);
    }
}
