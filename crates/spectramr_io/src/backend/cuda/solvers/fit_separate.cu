// The Gauss-Newton refinement and the two coefficients of `fit_spectral.cu`; the arithmetic of
// `solvers/fit/cpu_separate.rs`.

struct SpFit {
    double2 q[2][SP_E], c[2], residual[SP_E], r12;
    double r11, r22, size;

    __device__ void at(const SpShape& s, const SpParts& p, const double2* z, double f,
                       double rate) {
        r11 = 0.0;
        for (unsigned j = 0; j < s.e; j++) {
            double sin_, cos_;
            sincos(SP_TAU * f * p.t[j], &sin_, &cos_);
            double d = exp(-rate * p.t[j]);
            q[0][j] = make_double2(d * cos_, d * sin_);
            q[1][j] = sp_mul(q[0][j], sp_at(p.a, j));
            r11 += sp_size2(q[0][j]);
        }
        r11 = sqrt(r11);
        r12 = make_double2(0.0, 0.0);
        for (unsigned j = 0; j < s.e; j++) {
            q[0][j] = make_double2(q[0][j].x / r11, q[0][j].y / r11);
            r12 = sp_add(r12, sp_cmul(q[0][j], q[1][j]));
        }
        r22 = 0.0;
        for (unsigned j = 0; j < s.e; j++) {
            q[1][j] = sp_sub(q[1][j], sp_mul(r12, q[0][j]));
            r22 += sp_size2(q[1][j]);
        }
        r22 = sqrt(r22);
        c[0] = c[1] = make_double2(0.0, 0.0);
        for (unsigned j = 0; j < s.e; j++) {
            q[1][j] = make_double2(q[1][j].x / r22, q[1][j].y / r22);
            c[0] = sp_add(c[0], sp_cmul(q[0][j], z[j]));
            c[1] = sp_add(c[1], sp_cmul(q[1][j], z[j]));
        }
        size = 0.0;
        for (unsigned j = 0; j < s.e; j++) {
            residual[j] = sp_sub(z[j], sp_add(sp_mul(q[0][j], c[0]), sp_mul(q[1][j], c[1])));
            size += sp_size2(residual[j]);
        }
    }

    __device__ void step(const SpShape& s, const SpParts& p, const double2* z, double& df,
                         double& dr) const {
        double2 d[2][SP_E];
        for (unsigned j = 0; j < s.e; j++) {
            double2 m = sp_sub(z[j], residual[j]);
            d[0][j] = make_double2(-SP_TAU * p.t[j] * m.y, SP_TAU * p.t[j] * m.x);
            d[1][j] = make_double2(-p.t[j] * m.x, -p.t[j] * m.y);
        }
        unsigned n = 1 + s.fit_rate;
        for (unsigned a = 0; a < n; a++) {
            for (unsigned k = 0; k < 2; k++) {
                double2 along = make_double2(0.0, 0.0);
                for (unsigned j = 0; j < s.e; j++) along = sp_add(along, sp_cmul(q[k][j], d[a][j]));
                for (unsigned j = 0; j < s.e; j++) d[a][j] = sp_sub(d[a][j], sp_mul(along, q[k][j]));
            }
        }
        double g0 = 0.0, g1 = 0.0, h00 = 0.0, h01 = 0.0, h11 = 0.0;
        for (unsigned j = 0; j < s.e; j++) {
            g0 += sp_cmul(d[0][j], residual[j]).x;
            h00 += sp_cmul(d[0][j], d[0][j]).x;
        }
        df = 0.0;
        dr = 0.0;
        if (!s.fit_rate) {
            if (h00 > 0.0) df = g0 / h00;
            return;
        }
        for (unsigned j = 0; j < s.e; j++) {
            g1 += sp_cmul(d[1][j], residual[j]).x;
            h11 += sp_cmul(d[1][j], d[1][j]).x;
            h01 += sp_cmul(d[0][j], d[1][j]).x;
        }
        double det = h00 * h11 - h01 * h01;
        if (det > 1e-12 * h00 * h11) {
            df = (h11 * g0 - h01 * g1) / det;
            dr = (h00 * g1 - h01 * g0) / det;
        }
    }
};

extern "C" __global__ void sp_separate(const float2* start, const float2* y, const double* table,
                                       float2* out, unsigned e, unsigned coils, unsigned grid, unsigned k, unsigned rates,
                                     unsigned keep, unsigned refine, unsigned newton,
                                     unsigned fit_rate, unsigned long long hw,
                                       unsigned items) {
    SpShape s = {e, coils, grid, k, rates, keep, refine, newton, fit_rate};
    ULL px = SV_E;
    if (px >= hw) return;
    SpParts p(s, table);
    SV_ITEMS(it, items) {
        const float2* from = start + it * 2ull * hw + px;
        float2* o = out + it * 6ull * hw + px;
        for (unsigned q = 0; q < 6; q++) o[q * hw] = SP_NAN;
        o[5 * hw] = make_float2(0.f, 0.f);
        double f = from[0].x;
        if (isnan(f)) continue;
        double2 z[SP_E];
        for (unsigned j = 0; j < s.e; j++) {
            float2 v = y[it * (ULL)s.e * hw + j * hw + px];
            z[j] = make_double2(v.x, v.y);
        }
        double rate = p.rates[(unsigned)from[hw].x];
        SpFit fits[2];
        unsigned cur = 0;
        fits[cur].at(s, p, z, f, rate);
        for (unsigned n = 0; n < s.newton; n++) {
            double df, dr, alpha = 1.0;
            fits[cur].step(s, p, z, df, dr);
            for (unsigned h = 0; h < 6; h++) {
                double nf = f + alpha * df;
                double nr = s.fit_rate ? fmax(rate + alpha * dr, 0.0) : rate;
                fits[1 - cur].at(s, p, z, nf, nr);
                if (fits[1 - cur].size < fits[cur].size) {
                    f = nf;
                    rate = nr;
                    cur = 1 - cur;
                    break;
                }
                alpha *= 0.5;
            }
        }
        const SpFit& fit = fits[cur];
        double2 fat = make_double2(fit.c[1].x / fit.r22, fit.c[1].y / fit.r22);
        double2 water = sp_sub(fit.c[0], sp_mul(fit.r12, fat));
        water = make_double2(water.x / fit.r11, water.y / fit.r11);
        double w = sqrt(sp_size2(water)), a = sqrt(sp_size2(fat));
        double fraction = w + a > 0.0 ? a / (w + a) : 0.0;
        o[0] = make_float2((float)water.x, (float)water.y);
        o[hw] = make_float2((float)fat.x, (float)fat.y);
        o[2 * hw] = make_float2((float)fraction, 0.f);
        o[3 * hw] = make_float2((float)sp_wrap(f, p.half), 0.f);
        o[4 * hw] = make_float2((float)(rate * 1e-3), 0.f);
        o[5 * hw] = make_float2(1.f, 0.f);
    }
}
