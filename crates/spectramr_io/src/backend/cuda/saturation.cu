// Launch entry of kernels/saturation; the parts are saturation_matrix.cu and saturation_action.cu.

// Cells first .. first + width of ncell; out (image, cell). `acts` as Spec::acts.
extern "C" __global__ void sa_prepare(const double* spec, const float* t1_ms, const float* t2_ms,
                                      const float* pd, const float* ppm, const float* b0,
                                      const float* b1, const float* pools, double* scratch,
                                      float* out, int* status, sa_u32 ncell, sa_u32 first,
                                      sa_u32 width, sa_u32 acts) {
    sa_u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= width || first + t >= ncell) return;
    sa_u32 cell = first + t;
    const double* head = spec;
    sa_u32 images = (sa_u32)head[1], s = (sa_u32)head[0];
    const double* image = spec + SA_HEAD + 3 * s;
    const double* pulse = image + 2 * images;
    SaCell c;
    c.table = pulse + (sa_u32)head[2];
    const float* maps[6] = {t1_ms, t2_ms, pd, ppm, b0, b1};
    int flag = sa_cell(c, head, spec, maps, pools, cell, ncell);
    if (flag || pd[cell] == 0.0f) {
        if (flag) atomicOr(status, flag);
        for (sa_u32 e = 0; e < images; ++e) out[(size_t)e * ncell + cell] = 1.0f;
        return;
    }
    // The matrices of `chunk`: of a gap where the train acts on states, else of the full state.
    sa_u32 n = acts ? 2 * s + 2 : 3 * s + 5, m = s + 3, full = acts ? 6 : 10;
    SaMat f[10], r[12];
    double* at = scratch + t;
    for (sa_u32 k = 0; k < full; ++k, at += (size_t)n * n * width) f[k] = {at, n, width};
    for (int k = 0; k < 12; ++k, at += (size_t)m * m * width) r[k] = {at, m, width};
    double* coef = at;
    SaMat delay = r[6], before = r[7], train = r[8], ready = r[9], cycle = r[10], along = r[11];
    sa_free(c, r[0]);
    sa_copy(delay, sa_exp(r, head[10]));
    sa_free(c, r[0]);
    sa_copy(before, sa_exp(r, head[11]));
    double turn = cos(head[14] * c.b1 * (SA_TAU / 360.0));
    for (sa_u32 i = 0; i < m; ++i)
        for (sa_u32 j = 0; j <= s; ++j) before.at(i, j) *= turn;
    bool steady = head[4] != 0.0;
    double e1 = exp(-head[13] * 1e3 / (double)t1_ms[cell]);
    double reference = steady ? (1.0 - e1) / (1.0 - turn * e1) : 1.0;
    double x[SA_STATE];
    x[0] = x[m - 1] = 1.0;
    for (sa_u32 k = 0; k <= s; ++k) x[k + 1] = c.ratio[k];
    SaMat across = f[0];
    if (acts && head[5] > 1.0) across = sa_gap(c, head[9], f, r, along);
    SaSeries series;
    double kept[SA_STATE + 1][2 * SA_STATE], size[SA_STATE + 1];
    for (sa_u32 e = 0; e < images; ++e) {
        if (!steady && e > 0) sa_on(before, x);
        const double* im = image + 2 * e;
        if (!acts || im[1] == 0.0) {
            sa_train(c, head, pulse, im, f, r, train);
            sa_mul(ready, delay, train);
            if (steady) {
                sa_mul(cycle, ready, before);
                sa_fixed(cycle, x);
            } else {
                sa_on(ready, x);
            }
            out[(size_t)e * ncell + cell] = (float)(x[0] / reference);
            continue;
        }
        sa_series(c, head, pulse, im, coef, width, series);
        // action.rs steady: `v` goes through the cycle, first the state itself and then residuals.
        double res[SA_STATE], v[SA_STATE];
        sa_u32 most = steady ? m + 1 : 0, d = m - 1;
        for (sa_u32 i = 0; i < m; ++i) v[i] = x[i];
        for (sa_u32 turnover = 0;; ++turnover) {
            if (steady) sa_on(before, v);
            sa_act(s, series, head, pulse, across, along, v);
            sa_on(delay, v);
            if (!steady) {
                for (sa_u32 i = 0; i < m; ++i) x[i] = v[i];
                break;
            }
            if (turnover == 0) {
                for (sa_u32 i = 0; i < d; ++i) res[i] = v[i] - x[i];
                res[d] = 0.0;
            } else {
                double *p = kept[turnover - 1], *q = p + SA_STATE;
                for (sa_u32 i = 0; i < m; ++i) {
                    p[i] = res[i];
                    q[i] = i < d ? res[i] - v[i] : 0.0;
                }
                for (sa_u32 j = 0; j + 1 < turnover; ++j) {
                    double g = sa_dot(q, kept[j] + SA_STATE, d) / size[j];
                    for (sa_u32 i = 0; i < d; ++i) {
                        q[i] -= g * kept[j][SA_STATE + i];
                        p[i] -= g * kept[j][i];
                    }
                }
                size[turnover - 1] = sa_dot(q, q, d);
                if (size[turnover - 1] == 0.0) break;
                double g = sa_dot(res, q, d) / size[turnover - 1];
                for (sa_u32 i = 0; i < d; ++i) {
                    x[i] += g * p[i];
                    res[i] -= g * q[i];
                }
            }
            if (turnover == most || sa_dot(res, res, d) <= SA_RESIDUAL * SA_RESIDUAL) break;
            for (sa_u32 i = 0; i < m; ++i) v[i] = res[i];
        }
        out[(size_t)e * ncell + cell] = (float)(x[0] / reference);
    }
}
