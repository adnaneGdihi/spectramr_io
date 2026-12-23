// The types of `ft_amares` and the sums over the samples that `fit_amares.cu` takes.

#define FT_LINES 8
#define FT_Q 32
#define FT_PI 3.14159265358979323846

struct FtLines {
    unsigned k, q;
    const double *map, *lo, *hi, *start;
    const float2* y;  // the first sample that is fitted
    ULL stride;
    unsigned n;
    double t0, dt, scale;
};

__device__ double ft_tied(const FtLines& s, const double* x, unsigned r, unsigned j) {
    const double* t = s.map + 3 * (4 * r + j);
    return t[1] * x[(int)t[0]] + t[2];
}

// The arithmetic of `solvers/fit/cpu_amares_sums.rs`.

// `amp e^{i phase} e^{(-pi width + 2 pi i f) t}`.
struct FtWave {
    double amp, f, width, phase;
};

// A column of the Jacobian is `beta t^p` times the wave of amplitude one.
struct FtColumn {
    double2 beta;
    int p;
};

__device__ __forceinline__ double2 ft_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// `conj(a) b`
__device__ __forceinline__ double2 ft_cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
}

__device__ double2 ft_polar(double decay, double angle) {
    double sn, cs;
    sincos(angle, &sn, &cs);
    return make_double2(decay * cs, decay * sn);
}

__device__ double2 ft_at(const FtWave& w, double t) {
    return ft_polar(exp(-FT_PI * w.width * t), 2.0 * FT_PI * w.f * t + w.phase);
}

__device__ double2 ft_step(const FtWave& w, double dt) {
    return ft_polar(exp(-FT_PI * w.width * dt), 2.0 * FT_PI * w.f * dt);
}

// `sum_{n < len} (t0 + dt n)^k z^n`, `k = 0, 1, 2`, by binary doubling.
__device__ void ft_time_sums(double2 z, unsigned len, double t0, double dt, double2 out[3]) {
    double2 s0 = {0.0, 0.0}, s1 = {0.0, 0.0}, s2 = {0.0, 0.0}, zm = {1.0, 0.0};
    double m = 0.0;
    for (int bit = 31 - __clz(len); bit >= 0; bit--) {
        double2 u = make_double2(s1.x + s0.x * m, s1.y + s0.y * m);
        double2 v = make_double2(s2.x + s1.x * (2.0 * m) + s0.x * (m * m),
                                 s2.y + s1.y * (2.0 * m) + s0.y * (m * m));
        double2 a = ft_mul(zm, s0), b = ft_mul(zm, u), c = ft_mul(zm, v);
        s0 = make_double2(s0.x + a.x, s0.y + a.y);
        s1 = make_double2(s1.x + b.x, s1.y + b.y);
        s2 = make_double2(s2.x + c.x, s2.y + c.y);
        zm = ft_mul(zm, zm);
        m *= 2.0;
        if (len >> bit & 1) {
            s0 = make_double2(s0.x + zm.x, s0.y + zm.y);
            s1 = make_double2(s1.x + zm.x * m, s1.y + zm.y * m);
            s2 = make_double2(s2.x + zm.x * (m * m), s2.y + zm.y * (m * m));
            zm = ft_mul(zm, z);
            m += 1.0;
        }
    }
    double tt = t0 * t0, cross = 2.0 * t0 * dt, dd = dt * dt;
    out[0] = s0;
    out[1] = make_double2(s0.x * t0 + s1.x * dt, s0.y * t0 + s1.y * dt);
    out[2] = make_double2(s0.x * tt + s1.x * cross + s2.x * dd,
                          s0.y * tt + s1.y * cross + s2.y * dd);
}

// For every pair of columns of the lines `b <= a`, `add(a, i, b, j, sum_n Re(conj(J_ai) J_bj))`.
template <int K, int M, class Add>
__device__ void ft_gram(const FtLines& s, const FtWave* w, const FtColumn (&col)[K][M], Add add) {
    double2 first[K], step[K];
    for (unsigned r = 0; r < s.k; r++) {
        first[r] = ft_at(w[r], s.t0);
        step[r] = ft_step(w[r], s.dt);
    }
    for (unsigned a = 0; a < s.k; a++)
        for (unsigned b = 0; b <= a; b++) {
            double2 sums[3], weight = ft_cmul(first[a], first[b]);
            ft_time_sums(ft_cmul(step[a], step[b]), s.n, s.t0, s.dt, sums);
            for (int k = 0; k < 3; k++) sums[k] = ft_mul(weight, sums[k]);
            for (int i = 0; i < M; i++)
                for (int j = 0; j < M; j++) {
                    double2 v = ft_mul(ft_cmul(col[a][i].beta, col[b][j].beta),
                                       sums[col[a][i].p + col[b][j].p]);
                    add(a, i, b, j, v.x);
                }
        }
}

// With `res = sum waves - z`: `||res||^2`, and in `out[r][k]` the sum `sum_n t^k conj(u_r) res`.
// The loops over lines unroll, so the lines stay in registers.
template <int K>
__device__ double ft_project(const FtLines& s, const FtWave* w, double2 (&out)[K][2]) {
    double2 step[K], u[K], sum0[K], sum1[K];
#pragma unroll
    for (int r = 0; r < K; r++) {
        sum0[r] = sum1[r] = make_double2(0.0, 0.0);
        if (r < (int)s.k) step[r] = ft_step(w[r], s.dt);
    }
    double rr = 0.0;
    for (unsigned n = 0; n < s.n; n++) {
        float2 z = s.y[n * s.stride];
        double t = s.t0 + s.dt * n;
        double2 res = make_double2(-z.x / s.scale, -z.y / s.scale);
        // The recurrence of a line restarts every 32 samples, as on the host.
        bool restart = n % 32 == 0;
#pragma unroll
        for (int r = 0; r < K; r++) {
            if (r >= (int)s.k) continue;
            if (restart) u[r] = ft_at(w[r], t);
            res.x += w[r].amp * u[r].x;
            res.y += w[r].amp * u[r].y;
        }
        rr += res.x * res.x + res.y * res.y;
#pragma unroll
        for (int r = 0; r < K; r++) {
            if (r >= (int)s.k) continue;
            double2 e = ft_cmul(u[r], res);
            sum0[r].x += e.x;
            sum0[r].y += e.y;
            sum1[r].x += t * e.x;
            sum1[r].y += t * e.y;
            u[r] = ft_mul(u[r], step[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < K; r++) {
        out[r][0] = sum0[r];
        out[r][1] = sum1[r];
    }
    return rr;
}
