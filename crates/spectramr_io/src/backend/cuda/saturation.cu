// Saturation transfer on the device: kernels/saturation, one thread per cell, float64. The matrices
// of a thread lie interleaved with those of the others in a scratch the caller owns.

#define SA_PI 3.14159265358979323846
#define SA_TAU 6.28318530717958647693
#define SA_GAMMA 42.577
#define SA_CUT_HZ 1000.0
#define SA_TABLE 4096
#define SA_FIRST 1e-4
#define SA_LAST 3.0
// Scalars before the solutes in the table of Spec::flat.
#define SA_HEAD 16
// Kernels' MAX_SOLUTES, and the pools and full state that go with it.
#define SA_SOLUTES 8
#define SA_POOLS (SA_SOLUTES + 1)

typedef unsigned int sa_u32;

// Matrix element (i, j) is a[(i * n + j) * w]: n columns, w threads.
struct SaMat {
    double* a;
    sa_u32 n, w;
    __device__ double& at(sa_u32 i, sa_u32 j) const { return a[(size_t)(i * n + j) * w]; }
};

__device__ void sa_zero(SaMat m) {
    for (sa_u32 i = 0; i < m.n * m.n; ++i) m.a[(size_t)i * m.w] = 0.0;
}

__device__ void sa_copy(SaMat o, SaMat m) {
    for (sa_u32 i = 0; i < m.n * m.n; ++i) o.a[(size_t)i * m.w] = m.a[(size_t)i * m.w];
}

// o = a b; o is neither. Four rows by four columns at a time: the products wait for memory, and this
// loads each value of a and b a quarter as often. Every sum still runs over k upwards.
__device__ void sa_mul(SaMat o, SaMat a, SaMat b) {
    sa_u32 n = a.n;
    for (sa_u32 i = 0; i < n; i += 4) {
        for (sa_u32 j = 0; j < n; j += 4) {
            double s[4][4] = {};
            for (sa_u32 k = 0; k < n; ++k) {
                double u[4], v[4];
#pragma unroll
                for (sa_u32 q = 0; q < 4; ++q) {
                    u[q] = i + q < n ? a.at(i + q, k) : 0.0;
                    v[q] = j + q < n ? b.at(k, j + q) : 0.0;
                }
#pragma unroll
                for (sa_u32 q = 0; q < 16; ++q) s[q / 4][q % 4] += u[q / 4] * v[q % 4];
            }
#pragma unroll
            for (sa_u32 q = 0; q < 16; ++q)
                if (i + q / 4 < n && j + q % 4 < n) o.at(i + q / 4, j + q % 4) = s[q / 4][q % 4];
        }
    }
}

// o = x a + y I + c2 a2 + c3 a3 + c4 m; o may be m.
__device__ void sa_poly(SaMat o, const SaMat* e, double x, double y, double c2, double c3, double c4,
                        SaMat m) {
    for (sa_u32 i = 0; i < o.n; ++i)
        for (sa_u32 j = 0; j < o.n; ++j)
            o.at(i, j) = x * e[0].at(i, j) + c2 * e[1].at(i, j) + c3 * e[2].at(i, j) +
                         c4 * m.at(i, j) + (i == j ? y : 0.0);
}

// exp(e[0] t), left in the returned one of e[4], e[5]; e[0..6] is overwritten.
__device__ SaMat sa_exp(const SaMat* e, double t) {
    SaMat a = e[0];
    double norm = 0.0;
    for (sa_u32 i = 0; i < a.n; ++i) {
        double s = 0.0;
        for (sa_u32 j = 0; j < a.n; ++j) s += fabs(a.at(i, j));
        norm = s > norm ? s : norm;
    }
    int squarings = 0;
    double scale = t;
    while (norm * scale > 0.5) { scale *= 0.5; ++squarings; }
    for (sa_u32 i = 0; i < a.n * a.n; ++i) a.a[(size_t)i * a.w] *= scale;
    double c[13];
    c[0] = 1.0;
    for (int k = 1; k < 13; ++k) c[k] = c[k - 1] / k;
    sa_mul(e[1], a, a);
    sa_mul(e[2], e[1], a);
    sa_mul(e[3], e[1], e[1]);
    sa_poly(e[4], e, c[9], c[8], c[10], c[11], c[12], e[3]);
    sa_mul(e[5], e[4], e[3]);
    sa_poly(e[5], e, c[5], c[4], c[6], c[7], 1.0, e[5]);
    sa_mul(e[4], e[5], e[3]);
    sa_poly(e[4], e, c[1], c[0], c[2], c[3], 1.0, e[4]);
    SaMat now = e[4], next = e[5];
    for (int k = 0; k < squarings; ++k) {
        sa_mul(next, now, now);
        SaMat s = now; now = next; next = s;
    }
    return now;
}

// Lineshape::tabulated of kernels/saturation/lineshape.rs.
__device__ double sa_tabulated(const double* t, double x, double* slope) {
    if (x >= SA_LAST) { *slope = 0.0; return 0.0; }
    double step = log(SA_LAST / SA_FIRST) / (SA_TABLE - 1);
    double at = log(x / SA_FIRST) / step;
    at = at > 0.0 ? at : 0.0;
    int i = (int)at;
    i = i < SA_TABLE - 2 ? i : SA_TABLE - 2;
    double rise = t[i + 1] - t[i];
    double g = exp(t[i] + (at - i) * rise);
    *slope = g * rise / step;
    return g;
}

__device__ double sa_lineshape(int kind, const double* t, double offset_hz, double t2) {
    double w = SA_TAU * offset_hz * t2;
    if (kind == 2) return t2 / SA_PI / (1.0 + w * w);
    if (kind == 1) return t2 / sqrt(SA_TAU) * exp(-0.5 * w * w);
    double x = fabs(offset_hz) * t2, cut = SA_CUT_HZ * t2, slope;
    if (x >= cut) return t2 * sa_tabulated(t, x, &slope);
    double g = sa_tabulated(t, cut, &slope);
    return t2 * (g - 0.5 * slope * (1.0 - (x / cut) * (x / cut)));
}

struct SaCell {
    sa_u32 s;  // solutes; pool s is the bound one
    double ratio[SA_POOLS], rate[SA_POOLS], pr1[SA_POOLS];
    double r1, r2, bound_t2, bound_hz, line_hz, b1;
    const double *solute, *table;
    double field, train;
    int kind;
};

__device__ void sa_free(const SaCell& c, SaMat a) {
    sa_u32 last = a.n - 1;
    sa_zero(a);
    a.at(0, 0) = -c.r1;
    a.at(0, last) = c.r1;
    for (sa_u32 i = 0; i <= c.s; ++i) {
        double out = c.ratio[i] * c.rate[i];
        a.at(0, 0) -= out;
        a.at(0, i + 1) = c.rate[i];
        a.at(i + 1, 0) = out;
        a.at(i + 1, i + 1) = -(c.pr1[i] + c.rate[i]);
        a.at(i + 1, last) = c.pr1[i] * c.ratio[i];
    }
}

__device__ void sa_spin(SaMat a, sa_u32 at, double detuning, double w1, double r2, double r1,
                        double m0) {
    a.at(at, at) = a.at(at + 1, at + 1) = -r2;
    a.at(at, at + 1) = -detuning;
    a.at(at + 1, at) = detuning;
    a.at(at + 1, at + 2) = -w1;
    a.at(at + 2, at + 1) = w1;
    a.at(at + 2, at + 2) = -r1;
    a.at(at + 2, a.n - 1) = r1 * m0;
}

__device__ void sa_driven(const SaCell& c, SaMat a, double offset_hz, double b1_ut) {
    double w1 = SA_TAU * SA_GAMMA * b1_ut * c.b1, line = SA_TAU * (c.line_hz - offset_hz);
    sa_zero(a);
    sa_spin(a, 0, line, w1, c.r2, c.r1, 1.0);
    for (sa_u32 i = 0; i < c.s; ++i) {
        const double* p = c.solute + 3 * i;
        double shift = SA_TAU * p[0] * SA_GAMMA * c.field, out = c.ratio[i] * c.rate[i];
        sa_u32 at = 3 * i + 3;
        sa_spin(a, at, line + shift, w1, 1.0 / p[2], c.pr1[i], c.ratio[i]);
        for (sa_u32 d = 0; d < 3; ++d) {
            a.at(d, d) -= out;
            a.at(d, at + d) = c.rate[i];
            a.at(at + d, d) = out;
            a.at(at + d, at + d) -= c.rate[i];
        }
    }
    sa_u32 b = 3 * c.s + 3;
    double out = c.ratio[c.s] * c.rate[c.s], rf = 0.0;
    if (c.ratio[c.s] > 0.0)
        rf = SA_PI * w1 * w1 * sa_lineshape(c.kind, c.table, offset_hz - c.line_hz - c.bound_hz,
                                             c.bound_t2);
    a.at(2, 2) -= out;
    a.at(2, b) = c.rate[c.s];
    a.at(b, 2) = out;
    a.at(b, b) = -(c.pr1[c.s] + c.rate[c.s] + rf);
    a.at(b, b + 1) = c.pr1[c.s] * c.ratio[c.s];
}

// The vector v = m v, m overwritten: Gaussian elimination with partial pivoting.
__device__ void sa_fixed(SaMat m, double* v) {
    sa_u32 n = m.n - 1;
    for (sa_u32 i = 0; i < n; ++i)
        for (sa_u32 j = 0; j < n; ++j) m.at(i, j) = (i == j ? 1.0 : 0.0) - m.at(i, j);
    for (sa_u32 c = 0; c < n; ++c) {
        sa_u32 p = c;
        for (sa_u32 i = c + 1; i < n; ++i)
            if (fabs(m.at(i, c)) > fabs(m.at(p, c))) p = i;
        for (sa_u32 j = 0; j <= n; ++j) {
            double x = m.at(c, j);
            m.at(c, j) = m.at(p, j);
            m.at(p, j) = x;
        }
        for (sa_u32 i = c + 1; i < n; ++i) {
            double f = m.at(i, c) / m.at(c, c);
            for (sa_u32 j = c; j <= n; ++j) m.at(i, j) -= f * m.at(c, j);
        }
    }
    v[n] = 1.0;
    for (int i = (int)n - 1; i >= 0; --i) {
        double rest = 0.0;
        for (sa_u32 j = i + 1; j < n; ++j) rest += m.at(i, j) * v[j];
        v[i] = (m.at(i, n) - rest) / m.at(i, i);
    }
}

__device__ void sa_on(SaMat m, double* v) {
    double out[SA_POOLS + 2];
    for (sa_u32 i = 0; i < m.n; ++i) {
        out[i] = 0.0;
        for (sa_u32 j = 0; j < m.n; ++j) out[i] += m.at(i, j) * v[j];
    }
    for (sa_u32 i = 0; i < m.n; ++i) v[i] = out[i];
}

// The longitudinal map of a train into o; f are ten full matrices, r six reduced ones.
__device__ void sa_train(const SaCell& c, const double* head, const double* pulse,
                         const double* image, const SaMat* f, const SaMat* r, SaMat o) {
    if (image[1] == 0.0) {
        sa_free(c, r[0]);
        sa_copy(o, sa_exp(r, c.train));
        return;
    }
    double offset = image[0] * SA_GAMMA * c.field;
    sa_u32 steps = (sa_u32)head[2], left = (sa_u32)head[5] - 1;
    SaMat p = f[6], spare = f[7], base = f[8], last = f[9];
    // A mirrored pulse: `last` is the product of its first half in reverse order.
    bool mirrored = head[15] != 0.0;
    sa_u32 half = steps / 2, own = mirrored ? half + steps % 2 : steps;
    for (sa_u32 k = 0; k < own; ++k) {
        sa_driven(c, f[0], offset, image[1] * pulse[k]);
        SaMat step = sa_exp(f, head[8]);
        if (k == 0) {
            sa_copy(p, step);
            if (mirrored) sa_copy(last, step);
            continue;
        }
        sa_mul(spare, step, p);
        SaMat s = p; p = spare; spare = s;
        if (mirrored && k < half) {
            sa_mul(spare, last, step);
            s = last; last = spare; spare = s;
        }
    }
    if (mirrored) {
        sa_mul(spare, last, p);
        SaMat s = p; p = spare; spare = s;
    }
    if (left > 0) {
        sa_driven(c, f[0], offset, 0.0);
        sa_mul(base, sa_exp(f, head[9]), p);
        for (;;) {
            if (left & 1) {
                sa_mul(spare, p, base);
                SaMat s = p; p = spare; spare = s;
            }
            left >>= 1;
            if (left == 0) break;
            sa_mul(spare, base, base);
            SaMat s = base; base = spare; spare = s;
        }
    }
    for (sa_u32 i = 0; i < o.n; ++i)
        for (sa_u32 j = 0; j < o.n; ++j)
            o.at(i, j) = p.at(i <= c.s ? 3 * i + 2 : 2 * c.s + 2 + i,
                              j <= c.s ? 3 * j + 2 : 2 * c.s + 2 + j);
}

// The checks and derived rates of Cell::new. Returns 0, or the refusal's flag.
__device__ int sa_cell(SaCell& c, const double* head, const double* spec, const float* const* m,
                       const float* pools, sa_u32 i, sa_u32 ncell) {
    double v[6], row[4 + 2 * SA_SOLUTES];
    for (int k = 0; k < 6; ++k) {
        v[k] = m[k][i];
        if (!isfinite(v[k])) return 1;
    }
    c.s = (sa_u32)head[0];
    for (sa_u32 k = 0; k < 4 + 2 * c.s; ++k) {
        row[k] = pools[(size_t)k * ncell + i];
        if (!isfinite(row[k]) || (k != 3 && row[k] < 0.0)) return 1;
    }
    if (v[2] < 0.0) return 1;
    if (v[2] == 0.0) return 0;
    if (v[0] <= 0.0 || v[1] <= 0.0 || (row[0] > 0.0 && row[2] <= 0.0)) return 1;
    c.solute = spec + SA_HEAD;
    for (sa_u32 k = 0; k < c.s; ++k) {
        c.ratio[k] = row[4 + 2 * k];
        c.rate[k] = row[5 + 2 * k];
        c.pr1[k] = 1.0 / c.solute[3 * k + 1];
    }
    c.ratio[c.s] = row[0];
    c.rate[c.s] = row[1];
    c.pr1[c.s] = 1.0 / head[7];
    double seen = 1e3 / v[0];
    c.r1 = seen;
    for (sa_u32 k = 0; k <= c.s; ++k) {
        double gap = c.pr1[k] - seen, out = c.ratio[k] * c.rate[k];
        if (out > 0.0) {
            if (gap + c.rate[k] <= 0.0) return 2;
            c.r1 -= out * gap / (gap + c.rate[k]);
        }
    }
    if (c.r1 <= 0.0) return 2;
    c.field = head[6];
    c.r2 = 1e3 / v[1];
    c.bound_t2 = row[2] * 1e-6;
    c.bound_hz = row[3] * SA_GAMMA * c.field;
    c.line_hz = v[4] + v[3] * SA_GAMMA * c.field;
    c.b1 = v[5];
    c.train = head[12];
    c.kind = (int)head[3];
    return 0;
}

// Cells first .. first + width of ncell; out (image, cell).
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
    sa_u32 n = 3 * s + 5, m = s + 3;
    SaMat f[10], r[12];
    double* at = scratch + t;
    for (int k = 0; k < 10; ++k, at += (size_t)n * n * width) f[k] = {at, n, width};
    for (int k = 0; k < 12; ++k, at += (size_t)m * m * width) r[k] = {at, m, width};
    SaMat delay = r[6], before = r[7], train = r[8], ready = r[9], cycle = r[10];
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
    double state[SA_POOLS + 2];
    state[0] = state[m - 1] = 1.0;
    for (sa_u32 k = 0; k <= s; ++k) state[k + 1] = c.ratio[k];
    for (sa_u32 e = 0; e < images; ++e) {
        sa_train(c, head, pulse, image + 2 * e, f, r, train);
        sa_mul(ready, delay, train);
        if (steady) {
            sa_mul(cycle, ready, before);
            sa_fixed(cycle, state);
        } else {
            if (e > 0) sa_on(before, state);
            sa_on(ready, state);
        }
        out[(size_t)e * ncell + cell] = (float)(state[0] / reference);
    }
}
