// `ft_dsc`: `solvers/fit/cpu_dsc.rs`. The table is `P (E, lags)` then the AIF.

#define FT_DSC 256

// The `n / 2`-th smallest of `v`, which is left sorted.
__device__ double ft_median(double* v, unsigned n) {
    for (unsigned i = 1; i < n; i++) {
        double x = v[i];
        unsigned j = i;
        for (; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
        v[j] = x;
    }
    return v[n / 2];
}

__device__ bool ft_bolus(const double* c, unsigned e, double min_snr) {
    if (min_snr <= 0.0) return true;
    double v[FT_DSC], peak = -1.0e300;
    for (unsigned k = 0; k + 2 < e; k++) {
        v[k] = fabs(c[k + 2] - 2.0 * c[k + 1] + c[k]);
        peak = fmax(peak, (c[k] + c[k + 1] + c[k + 2]) / 3.0);
    }
    double sigma = ft_median(v, e - 2) / (0.6745 * sqrt(6.0));
    for (unsigned k = 0; k < e; k++) v[k] = c[k];
    return peak - ft_median(v, e) > min_snr * sigma;
}

extern "C" __global__ void ft_dsc(const float2* y, const double* table, float2* out, unsigned e,
                                  unsigned lags, unsigned long long hw, double dt,
                                  double min_snr, unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    const double* aif = table + (ULL)lags * e;
    SV_ITEMS(it, items) {
        double c[FT_DSC];
        for (unsigned k = 0; k < e; k++) c[k] = y[it * (ULL)e * hw + k * hw + px].x;
        float2* o = out + it * 5ULL * hw + px;
        for (unsigned q = 0; q < 4; q++) o[q * hw] = FT_NAN;
        o[4 * hw] = make_float2(0.f, 0.f);
        if (!ft_bolus(c, e, min_snr)) continue;
        double cbf = -1.0e300;
        unsigned at = 0;
        for (unsigned lag = 0; lag < lags; lag++) {
            double r = 0.0;
            for (unsigned k = 0; k < e; k++) r += table[(ULL)k * lags + lag] * c[k];
            if (r > cbf) {
                cbf = r;
                at = lag;
            }
        }
        double area = 0.0, arterial = 0.0;
        for (unsigned k = 0; k < e; k++) {
            area += c[k];
            arterial += aif[k];
        }
        area -= 0.5 * (c[0] + c[e - 1]);
        arterial -= 0.5 * (aif[0] + aif[e - 1]);
        double cbv = area / arterial;
        if (!(cbf > 0.0 && cbv > 0.0 && isfinite(cbf) && isfinite(cbv))) continue;
        double lag = at < e ? (double)at : (double)at - (double)lags;
        o[0] = make_float2((float)cbf, 0.f);
        o[hw] = make_float2((float)cbv, 0.f);
        o[2 * hw] = make_float2((float)(cbv / cbf), 0.f);
        o[3 * hw] = make_float2((float)(lag * dt), 0.f);
        o[4 * hw] = make_float2(1.f, 0.f);
    }
}
