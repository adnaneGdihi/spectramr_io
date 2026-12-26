// The rows of the linear-combination fit and their normal equations; the arithmetic of
// `solvers/fit/lcm/model.rs`, `normal.rs`, a block per voxel.

struct LcTable {
    const double *norms, *splines, *starts;
    const double2 *basis, *tw;
    __device__ LcTable(const LcJob& j, const double* t) {
        unsigned c = j.columns();
        norms = t;
        basis = (const double2*)(norms + j.k + (j.k & 1));
        splines = (const double*)(basis + (ULL)j.k * j.n);
        starts = splines + (j.splines ? 5ull * j.rows + (j.rows & 1) : 0);
        tw = (const double2*)(starts + 6ull * c * (j.rows + c));
    }
};

// The unknowns `j < 3 k + 2` as columns of the window's rows.
__device__ double lc_column(const LcJob& j, const LcSpace& s, const double* x, unsigned c,
                            unsigned i) {
    unsigned m = c % j.k;
    if (c < j.k) return s.u[(ULL)m * j.rows + i].x;
    if (c < 2 * j.k) return -2.0 * LC_PI * x[m] * s.tu[(ULL)m * j.rows + i].y;
    if (c < 3 * j.k) return -LC_PI * x[m] * s.tu[(ULL)m * j.rows + i].x;
    if (c == 3 * j.k) return -s.z[i].y;
    return -s.z[i].y * (j.ppm * (i - 0.5 * (j.rows - 1)));
}

__device__ __forceinline__ void lc_pair(unsigned e, unsigned& a, unsigned& b) {
    a = (unsigned)((sqrt(8.0 * e + 1.0) - 1.0) * 0.5);
    while (a * (a + 1) / 2 > e) a--;
    while ((a + 1) * (a + 2) / 2 <= e) a++;
    b = e - a * (a + 1) / 2;
}

__device__ void lc_put(double* a, unsigned q, unsigned i, unsigned j, double v) {
    a[(ULL)max(i, j) * q + min(i, j)] = v;
}

__device__ void lc_time_normal(const LcJob& j, const LcSpace& s, const double* x, double* a,
                               double* g, double* rr) {
    unsigned k = j.k, r = j.rows, q = j.q(), phase = 3 * k, nt = blockDim.x;
    double2* res = (double2*)s.res;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < r; i += nt) {
        double2 e = make_double2(-s.z[i].x, -s.z[i].y);
        for (unsigned m = 0; m < k; m++) {
            double2 u = s.u[(ULL)m * r + i];
            e.x += x[m] * u.x;
            e.y += x[m] * u.y;
        }
        res[i] = e;
    }
    unsigned pairs = k * (k + 1) / 2;
    lc_sums<5>(s, pairs, r, [&](unsigned e, unsigned i, double* v) {
        unsigned m, o;
        lc_pair(e, m, o);
        double2 l = s.u[(ULL)m * r + i], h = s.u[(ULL)o * r + i];
        double t = j.dt * (j.skip + i);
        double re = l.x * h.x + l.y * h.y, im = l.x * h.y - l.y * h.x;
        v[0] = re;
        v[1] = t * re;
        v[2] = t * im;
        v[3] = t * v[1];
        v[4] = t * v[2];
    });
    for (unsigned e = threadIdx.x; e < pairs; e += nt) {
        unsigned m, o;
        lc_pair(e, m, o);
        const double* v = s.sum + 5 * e;
        double pa = 2.0 * LC_PI * x[m], wa = LC_PI * x[m];
        double pb = 2.0 * LC_PI * x[o], wb = LC_PI * x[o];
        lc_put(a, q, m, o, v[0]);
        lc_put(a, q, k + o, m, -pb * v[2]);
        lc_put(a, q, 2 * k + o, m, -wb * v[1]);
        if (m != o) {
            lc_put(a, q, k + m, o, pa * v[2]);
            lc_put(a, q, 2 * k + m, o, -wa * v[1]);
        }
        lc_put(a, q, k + m, k + o, pa * pb * v[3]);
        lc_put(a, q, 2 * k + m, 2 * k + o, wa * wb * v[3]);
        lc_put(a, q, 2 * k + o, k + m, -pa * wb * v[4]);
        if (m != o) lc_put(a, q, 2 * k + m, k + o, wa * pb * v[4]);
    }
    lc_sums<6>(s, k, r, [&](unsigned m, unsigned i, double* v) {
        double2 u = s.u[(ULL)m * r + i], z = s.z[i], e = res[i];
        double2 w = make_double2(z.x + e.x, z.y + e.y);
        double t = j.dt * (j.skip + i);
        v[0] = u.x * w.y - u.y * w.x;
        v[1] = t * (u.x * w.x + u.y * w.y);
        v[2] = t * v[0];
        v[3] = u.x * e.x + u.y * e.y;
        v[4] = t * v[3];
        v[5] = t * (u.x * e.y - u.y * e.x);
    });
    for (unsigned m = threadIdx.x; m < k; m += nt) {
        const double* v = s.sum + 6 * m;
        double pa = 2.0 * LC_PI * x[m], wa = LC_PI * x[m];
        lc_put(a, q, phase, m, -v[0]);
        lc_put(a, q, phase, k + m, pa * v[1]);
        lc_put(a, q, phase, 2 * k + m, wa * v[2]);
        g[m] = v[3];
        g[k + m] = pa * v[5];
        g[2 * k + m] = -wa * v[4];
    }
    lc_sums<3>(s, 1, r, [&](unsigned, unsigned i, double* v) {
        double2 z = s.z[i], e = res[i];
        double2 w = make_double2(z.x + e.x, z.y + e.y);
        v[0] = w.x * w.x + w.y * w.y;
        v[1] = z.x * e.y - z.y * e.x;
        v[2] = e.x * e.x + e.y * e.y;
    });
    if (threadIdx.x == 0) {
        lc_put(a, q, phase, phase, s.sum[0]);
        g[phase] = s.sum[1];
        g[phase + 1] = 0.0;
        *rr = s.sum[2];
    }
    __syncthreads();
}

__device__ void lc_window_normal(const LcJob& j, const LcSpace& s, const double* splines,
                                 const double* x, double* a, double* g, double* rr) {
    unsigned k = j.k, r = j.rows, q = j.q(), first = 3 * k + 2, nt = blockDim.x;
    const double* beta = x + first;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < r; i += nt) {
        const double* b = splines + 5 * i;
        double e = -s.z[i].x;
        for (unsigned m = 0; m < k; m++) e += x[m] * s.u[(ULL)m * r + i].x;
        for (unsigned v = 0; v < 4; v++) e += beta[(unsigned)b[0] + v] * b[1 + v];
        s.res[i] = e;
    }
    unsigned pairs = first * (first + 1) / 2;
    lc_sums<1>(s, pairs, r, [&](unsigned e, unsigned i, double* v) {
        unsigned c, o;
        lc_pair(e, c, o);
        v[0] = lc_column(j, s, x, c, i) * lc_column(j, s, x, o, i);
    });
    for (unsigned e = threadIdx.x; e < pairs; e += nt) {
        unsigned c, o;
        lc_pair(e, c, o);
        a[(ULL)c * q + o] = s.sum[e];
    }
    lc_sums<1>(s, first, r, [&](unsigned c, unsigned i, double* v) {
        v[0] = lc_column(j, s, x, c, i) * s.res[i];
    });
    for (unsigned c = threadIdx.x; c < first; c += nt) g[c] = s.sum[c];
    __syncthreads();
    // The rows of the splines: entry (b, c), each over the rows that hold spline b.
    unsigned wide = first + 5, count = j.splines * wide;
    for (unsigned e = threadIdx.x; e < count; e += nt) {
        unsigned b = e / wide, c = e % wide;
        // c: the columns of the signals and phases, the four splines from b - 3 to b, the residual.
        int other = (int)(c - first) + (int)b - 3;
        if (c >= first && c < first + 4 && other < 0) continue;
        double acc = 0.0;
        // The splines' intervals are equal, so the rows of spline b lie in four of them.
        double each = (double)(r - 1) / (j.splines - 3);
        int from = max(0, (int)floor(((int)b - 3) * each) - 1);
        int to = min((int)r, (int)ceil((b + 1) * each) + 2);
        for (int i = from; i < to; i++) {
            const double* v = splines + 5 * i;
            int at = (int)b - (int)v[0];
            if (at < 0 || at > 3) continue;
            double with;
            if (c < first) {
                with = lc_column(j, s, x, c, i);
            } else if (c < first + 4) {
                int o = other - (int)v[0];
                if (o < 0 || o > 3) continue;
                with = v[1 + o];
            } else {
                with = s.res[i];
            }
            acc += v[1 + at] * with;
        }
        if (c < first) a[(ULL)(first + b) * q + c] = acc;
        else if (c < first + 4) a[(ULL)(first + b) * q + first + other] = acc;
        else g[first + b] = acc;
    }
    lc_sums<1>(s, 1, r, [&](unsigned, unsigned i, double* v) { v[0] = s.res[i] * s.res[i]; });
    if (threadIdx.x == 0) *rr = s.sum[0];
    __syncthreads();
}

// The rows, the residual and the normal equations at `x`.
__device__ void lc_assemble(const LcJob& j, const LcSpace& s, const LcTable& t, const double* x,
                            double* a, double* g, double* rr) {
    unsigned k = j.k, r = j.rows, q = j.q(), nt = blockDim.x;
    __syncthreads();
    for (unsigned e = threadIdx.x; e < q * q; e += nt) a[e] = 0.0;
    auto wave = [&](unsigned m, unsigned i) {
        double time = j.dt * i;
        double2 v = lc_polar(exp(-LC_PI * x[2 * k + m] * time), 2.0 * LC_PI * x[k + m] * time);
        return cx_mul(t.basis[(ULL)m * j.n + i], v);
    };
    if (j.m) {
        for (unsigned m = 0; m < k; m++) {
            lc_window(j, s, t.tw, [&](unsigned i) { return wave(m, i); }, s.u + (ULL)m * r);
            lc_window(j, s, t.tw, [&](unsigned i) {
                double2 v = wave(m, i);
                double time = j.dt * i;
                return make_double2(v.x * time, v.y * time);
            }, s.tu + (ULL)m * r);
        }
    } else {
        for (unsigned e = threadIdx.x; e < k * r; e += nt) s.u[e] = wave(e / r, j.skip + e % r);
    }
    for (unsigned i = threadIdx.x; i < r; i += nt) {
        double slope = j.m ? x[3 * k + 1] * (j.ppm * (i - 0.5 * (r - 1))) : 0.0;
        s.z[i] = cx_mul(s.data[i], lc_polar(1.0, -x[3 * k] - slope));
    }
    if (j.m) lc_window_normal(j, s, t.splines, x, a, g, rr);
    else lc_time_normal(j, s, x, a, g, rr);
}

// `penalties` of the host; thread 0 writes `out = {smoothness, priors}`.
__device__ void lc_penalties(const LcJob& j, const double* x, double* a, double* g,
                             const double* rr, double* out) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned k = j.k, q = j.q(), first = 3 * k + 2;
        double smooth = 0.0, prior = 0.0;
        const double w[3] = {1.0, -2.0, 1.0};
        for (unsigned row = 0; row + 2 < j.splines; row++)
            for (unsigned i = 0; i < 3; i++)
                for (unsigned l = 0; l < 3; l++) {
                    double v = j.smooth * w[i] * w[l], push = v * x[first + row + l];
                    g[first + row + i] += push;
                    smooth += push * x[first + row + i];
                    if (l <= i) a[(ULL)(first + row + i) * q + first + row + l] += v;
                }
        double noise = (*rr + smooth) / j.effective;
        for (unsigned c = 0; c < 2; c++) {
            if (j.sd[c] == 0.0) continue;
            unsigned at = (c + 1) * k;
            double mean = 0.0, weight = 1.0 / (j.sd[c] * j.sd[c]);
            for (unsigned i = 0; i < k; i++) mean += x[at + i];
            mean /= k;
            for (unsigned i = 0; i < k; i++) {
                double off = x[at + i] - mean;
                prior += weight * off * off;
                g[at + i] += noise * weight * off;
                for (unsigned l = 0; l <= i; l++)
                    a[(ULL)(at + i) * q + at + l] += noise * weight * ((i == l) - 1.0 / k);
            }
        }
        if (j.sd[2] > 0.0) {
            unsigned at = 3 * k + 1;
            double weight = 1.0 / (j.sd[2] * j.sd[2]);
            prior += weight * x[at] * x[at];
            g[at] += noise * weight * x[at];
            a[(ULL)at * q + at] += noise * weight;
        }
        out[0] = smooth;
        out[1] = prior;
    }
    __syncthreads();
}

// The fitted signal or, with a window, the baseline over the n-point spectrum: `Rows::curve`.
__device__ void lc_curve(const LcJob& j, const LcSpace& s, const LcTable& t, double peak,
                         float2* o, ULL hw) {
    unsigned k = j.k, n = j.n;
    const double* x = s.x;
    double scale = j.m ? sqrt((double)j.m / (2.0 * n)) : 1.0;
    double2 turn = lc_polar(1.0, x[3 * k]);
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        double2 v = make_double2(0.0, 0.0);
        if (j.m) {
            double bin = ((double)i - n / 2) * j.m / n - j.first, at = bin / (j.rows - 1);
            if (at >= 0.0 && at <= 1.0) {
                unsigned parts = j.splines - 3;
                double f = at * parts;
                unsigned from = min((unsigned)floor(f), parts - 1);
                f -= from;
                double h = 1.0 - f;
                const double* b = x + 3 * k + 2 + from;
                v.x = scale * (b[0] * (h * h * h / 6.0) +
                               b[1] * ((3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0) +
                               b[2] * ((3.0 * h * h * h - 6.0 * h * h + 4.0) / 6.0) +
                               b[3] * (f * f * f / 6.0));
            }
        } else {
            double time = j.dt * i;
            for (unsigned m = 0; m < k; m++) {
                double2 w = cx_mul(t.basis[(ULL)m * n + i],
                                   lc_polar(x[m] * exp(-LC_PI * x[2 * k + m] * time),
                                            2.0 * LC_PI * x[k + m] * time));
                v = make_double2(v.x + w.x, v.y + w.y);
            }
            v = cx_mul(turn, v);
        }
        o[i * hw] = make_float2((float)(v.x * peak), (float)(v.y * peak));
    }
}
