// The arithmetic of `solvers/qmri/cpu_siegert.rs`: planes b1, b1_peak, phase, valid of two images
// (items, 2, C, h, w).
extern "C" __global__ void bs_field(const float2* y, float2* planes, unsigned long long hw,
                                    unsigned coils, double k_bs, double nominal,
                                    double phase_max, double power_min, double spread,
                                    unsigned items) {
    const double tau = 6.28318530717958647693;
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        const float2* s0 = y + (ULL)it * 2 * coils * hw + v;
        const float2* s1 = s0 + coils * hw;
        double re = 0.0, im = 0.0, p0 = 0.0, p1 = 0.0;
        for (unsigned c = 0; c < coils; c++) {
            double ar = s0[c * hw].x, ai = s0[c * hw].y, br = s1[c * hw].x, bi = s1[c * hw].y;
            re += ar * br + ai * bi;
            im += ai * br - ar * bi;
            p0 += ar * ar + ai * ai;
            p1 += br * br + bi * bi;
        }
        double turn = atan2(im, re);
        double phase = turn <= phase_max - tau ? turn + tau : turn;
        double least = spread * (p0 + p1) / (re * re + im * im), rest = tau - phase;
        bool ok = p0 > power_min && p1 > power_min && phase > 0.0 && phase * phase > least
                  && rest > 0.0 && rest * rest > least;
        double peak = sqrt(phase / (2.0 * k_bs));
        float nan = __int_as_float(0x7fc00000);
        float2* o = planes + (ULL)it * 4 * hw + v;
        o[0] = make_float2(ok ? (float)(peak / nominal) : nan, 0.f);
        o[hw] = make_float2(ok ? (float)peak : nan, 0.f);
        o[2 * hw] = make_float2(ok ? (float)phase : nan, 0.f);
        o[3 * hw] = make_float2(ok ? 1.f : 0.f, 0.f);
    }
}
