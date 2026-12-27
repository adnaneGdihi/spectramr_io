// Launch entry of kernels/saturation; the parts are saturation_matrix.cu and saturation_action.cu.

// Matrices of a thread, `KEPT` of saturation.rs: six of sa_exp and those named in sa_prepare.
#define SA_KEPT 11

// Trains of one shaped pulse. Cells first .. first + width of ncell; b0 and b1 (field, cell), out (image, cell).
extern "C" __global__ void sa_prepare(const double* spec, const float* t1_ms, const float* t2_ms,
                                      const float* pd, const float* ppm, const float* b0,
                                      const float* b1, const float* pools, double* scratch,
                                      float* out, int* status, sa_u32 ncell, sa_u32 first,
                                      sa_u32 width) {
    sa_u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= width || first + t >= ncell) return;
    sa_u32 cell = first + t;
    const double* head = spec;
    sa_u32 images = (sa_u32)head[1], s = (sa_u32)head[0];
    const double* image = spec + SA_HEAD + 3 * s;
    const double* pulse = image + 3 * images;
    SaCell c;
    c.table = pulse + (sa_u32)head[2];
    const float* maps[6] = {t1_ms, t2_ms, pd, ppm, b0, b1};
    int flag = sa_cell(c, head, spec, maps, pools, cell, ncell);
    if (flag || pd[cell] == 0.0f) {
        if (flag) atomicOr(status, flag);
        for (sa_u32 e = 0; e < images; ++e) out[(size_t)e * ncell + cell] = 1.0f;
        return;
    }
    // The matrices of `chunk`.
    sa_u32 m = s + 3;
    SaMat r[SA_KEPT];
    double* at = scratch + t;
    for (int k = 0; k < SA_KEPT; ++k, at += (size_t)m * m * width) r[k] = {at, m, width};
    double* coef = at;
    SaMat delay = r[6], before = r[7], ready = r[8], cycle = r[9], recovery = r[10];
    sa_free(c, r[0]);
    sa_copy(delay, sa_exp(r, head[10]));
    sa_free(c, r[0]);
    sa_copy(recovery, sa_exp(r, head[11]));
    bool steady = head[4] != 0.0;
    double e1 = exp(-head[13] * 1e3 / (double)t1_ms[cell]);
    double reference = 1.0;
    double x[SA_STATE];
    x[0] = x[m - 1] = 1.0;
    for (sa_u32 k = 0; k <= s; ++k) x[k + 1] = c.ratio[k];
    SaSeries series;
    double kept[SA_STATE + 1][2 * SA_STATE], size[SA_STATE + 1];
    for (sa_u32 e = 0; e < images; ++e) {
        // Still the excitation of the image before.
        if (!steady && e > 0) sa_on(before, x);
        size_t place = sa_place(spec, head, e);
        if (e == 0 || place != sa_place(spec, head, e - 1)) {
            c.line_hz = (double)b0[place * ncell + cell] + (double)ppm[cell] * SA_GAMMA * c.field;
            c.b1 = b1[place * ncell + cell];
            double turn = cos(head[14] * c.b1 * (SA_TAU / 360.0));
            for (sa_u32 i = 0; i < m; ++i)
                for (sa_u32 j = 0; j < m; ++j)
                    before.at(i, j) = j <= s ? recovery.at(i, j) * turn : recovery.at(i, j);
            if (steady) reference = (1.0 - e1) / (1.0 - turn * e1);
        }
        const double* im = image + 3 * e;
        if (im[1] == 0.0) {
            sa_free(c, r[0]);
            sa_mul(ready, delay, sa_exp(r, c.train));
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
            sa_act(s, series, head, pulse, v);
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
