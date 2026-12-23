// `ft_tensor`: the arithmetic of `solvers/fit/cpu_tensor.rs`.

__device__ void ft_jacobi3(double a[3][3], double v[3][3]) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) v[i][j] = i == j ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 8; sweep++) {
        for (int pair = 0; pair < 3; pair++) {
            int p = pair == 2 ? 1 : 0, q = pair == 0 ? 1 : 2;
            if (a[p][q] == 0.0) continue;
            double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            double t = copysign(1.0, theta) / (fabs(theta) + hypot(theta, 1.0));
            double c = 1.0 / hypot(t, 1.0), s = t * c;
            for (int r = 0; r < 3; r++) {
                double x = a[r][p], y = a[r][q];
                a[r][p] = c * x - s * y;
                a[r][q] = s * x + c * y;
                x = v[r][p];
                y = v[r][q];
                v[r][p] = c * x - s * y;
                v[r][q] = s * x + c * y;
            }
            for (int k = 0; k < 3; k++) {
                double x = a[p][k], y = a[q][k];
                a[p][k] = c * x - s * y;
                a[q][k] = s * x + c * y;
            }
        }
    }
}

#define FT_FROM 9
#define FT_TENSOR 19

extern "C" __global__ void ft_tensor(const float2* coefficients, float2* out,
                                     unsigned long long hw, double floor_, unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    SV_ITEMS(it, items) {
        const float2* from = coefficients + it * (ULL)FT_FROM * hw + px;
        float2* o = out + it * (ULL)FT_TENSOR * hw + px;
        double c[FT_FROM];
        bool finite = true;
        for (int k = 0; k < FT_FROM; k++) {
            c[k] = from[k * hw].x;
            finite = finite && (k == 8 || isfinite(c[k]));
        }
        for (int q = 0; q + 1 < FT_TENSOR; q++) o[q * hw] = FT_NAN;
        o[(FT_TENSOR - 1) * hw] = make_float2(0.f, 0.f);
        if (!finite) continue;
        double a[3][3] = {{c[1], c[4], c[5]}, {c[4], c[2], c[6]}, {c[5], c[6], c[3]}}, v[3][3];
        ft_jacobi3(a, v);
        int order[3] = {0, 1, 2};
        for (int i = 1; i < 3; i++)
            for (int j = i; j > 0 && a[order[j]][order[j]] > a[order[j - 1]][order[j - 1]]; j--) {
                int k = order[j];
                order[j] = order[j - 1];
                order[j - 1] = k;
            }
        double l[3];
        for (int i = 0; i < 3; i++) l[i] = a[order[i]][order[i]];
        double md = (l[0] + l[1] + l[2]) / 3.0, size = 0.0, spread = 0.0;
        for (int i = 0; i < 3; i++) {
            size += l[i] * l[i];
            spread += (l[i] - md) * (l[i] - md);
        }
        double fa = size > floor_ ? sqrt(1.5 * spread / size) : 0.0;
        double dir[3] = {v[0][order[0]], v[1][order[0]], v[2][order[0]]};
        double lead = 0.0;
        for (int i = 2; i >= 0; i--)
            if (fabs(dir[i]) > 1e-6) lead = dir[i];
        double sign = lead < 0.0 ? -1.0 : 1.0;
        double maps[FT_TENSOR - 1] = {md,      fa,   l[0],          0.5 * (l[1] + l[2]),
                                      l[0],    l[1], l[2],          sign * dir[0],
                                      sign * dir[1], sign * dir[2], c[1],
                                      c[2],    c[3], c[4],          c[5],
                                      c[6],    exp(c[0]),           c[7]};
        if (!(c[8] == 1.0 && l[2] >= -sqrt(floor_))) continue;
        for (int q = 0; q + 1 < FT_TENSOR; q++) o[q * hw] = make_float2((float)maps[q], 0.f);
        o[(FT_TENSOR - 1) * hw] = make_float2(1.f, 0.f);
    }
}
