// `lc_fit`: `solvers/fit/lcm/voxel.rs`, a block per voxel.

#define LC_QNAN __int_as_float(0x7fc00000)
#define LC_PRESENT 0.25

__device__ double lc_lower(const LcJob& j, unsigned c) {
    return c < j.k ? 0.0 : c < 2 * j.k ? -j.reach : c < 3 * j.k ? 0.0 : -RT_INF_D;
}

__device__ double lc_upper(const LcJob& j, unsigned c) {
    return c < j.k ? RT_INF_D : c < 2 * j.k ? j.reach : c < 3 * j.k ? j.widest : RT_INF_D;
}

// The rows of the data turned back by `shift` Hz.
__device__ void lc_load(const LcJob& j, const LcSpace& s, const LcTable& t, double shift) {
    auto turned = [&](unsigned i) {
        return lc_mul(s.y[i], lc_polar(1.0, -2.0 * LC_PI * shift * j.dt * i));
    };
    __syncthreads();
    if (j.m) {
        lc_window(j, s, t.tw, turned, s.data);
        return;
    }
    for (unsigned i = threadIdx.x; i < j.rows; i += blockDim.x) s.data[i] = turned(j.skip + i);
    __syncthreads();
}

// The starting point in `s.x`; returns the energy a fit can explain.
__device__ double lc_start(const LcJob& j, const LcSpace& s, const LcTable& t, double* sh) {
    const double shares[3] = {0.05, 0.2, 0.5};
    unsigned c = j.columns(), r = j.rows, k = j.k, nt = blockDim.x, start = 0;
    ULL size = 2ull * c * (r + c);
    double best = -1.0, at = 0.0;
    // The coefficients of the best start wait in `w`, which holds q^2 >= 2 c.
    double2 *held = (double2*)s.w, *solved = (double2*)s.b;
    for (unsigned i = 0; i < j.shifts; i++) {
        double shift = ((double)i - j.shifts / 2) * j.step;
        lc_load(j, s, t, shift);
        lc_sums<2>(s, 3 * c, r, [&](unsigned e, unsigned n, double* v) {
            const double2* row = (const double2*)(t.starts + (e / c) * size) + (ULL)(e % c) * r;
            double2 p = lc_mul(row[n], s.data[n]);
            v[0] = p.x;
            v[1] = p.y;
        });
        for (unsigned b = 0; b < 3; b++) {
            double own = 0.0;
            const double2* q = (const double2*)s.sum + b * c;
            for (unsigned e = threadIdx.x; e < c; e += nt) own += q[e].x * q[e].x + q[e].y * q[e].y;
            double score = block_fold(own, sh, FoldAdd());
            __syncthreads();
            if (score > best) {
                best = score;
                at = shift;
                start = b;
                for (unsigned e = threadIdx.x; e < c; e += nt) held[e] = q[e];
                __syncthreads();
            }
        }
    }
    const double2* back = (const double2*)(t.starts + start * size) + (ULL)c * r;
    for (unsigned e = threadIdx.x; e < c; e += nt) {
        double2 acc = make_double2(0.0, 0.0);
        for (unsigned l = 0; l < c; l++) {
            double2 p = lc_mul(back[(ULL)e * c + l], held[l]);
            acc = make_double2(acc.x + p.x, acc.y + p.y);
        }
        solved[e] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double2 all = make_double2(0.0, 0.0);
        for (unsigned m = 0; m < k; m++) all = make_double2(all.x + solved[m].x, all.y + solved[m].y);
        double phase = atan2(all.y, all.x);
        double2 turn = lc_polar(1.0, -phase);
        for (unsigned m = 0; m < k; m++) {
            s.x[m] = fmax(lc_mul(solved[m], turn).x, 0.0);
            s.x[k + m] = fmin(fmax(at, -j.reach), j.reach);
            s.x[2 * k + m] = shares[start] * j.widest;
        }
        s.x[3 * k] = phase;
        s.x[3 * k + 1] = 0.0;
        for (unsigned b = 0; b < j.splines; b++) s.x[3 * k + 2 + b] = lc_mul(solved[k + b], turn).x;
    }
    lc_load(j, s, t, 0.0);
    lc_sums<1>(s, 1, r, [&](unsigned, unsigned i, double* v) {
        v[0] = s.data[i].x * s.data[i].x + s.data[i].y * s.data[i].y;
    });
    return lc_share(s.sum[0], sh) * (j.m ? 0.5 : 1.0);
}

__device__ void lc_set_free(const LcJob& j, const LcSpace& s, const double* x, const double* a,
                            const double* g) {
    unsigned q = j.q();
    __syncthreads();
    for (unsigned c = threadIdx.x; c < q; c += blockDim.x) {
        bool held = (x[c] <= lc_lower(j, c) && g[c] >= 0.0) || (x[c] >= lc_upper(j, c) && g[c] <= 0.0);
        bool slope = c == 3 * j.k + 1 && j.sd[2] == 0.0;
        s.free[c] = !held && !slope && a[(ULL)c * q + c] > 1e-30;
    }
    __syncthreads();
}

// The largest over the free unknowns, and sums over them.
template <class F>
__device__ double lc_most(const LcSpace& s, unsigned q, double* sh, F f) {
    double own = 0.0;
    for (unsigned c = threadIdx.x; c < q; c += blockDim.x)
        if (s.free[c]) own = fmax(own, f(c));
    double v = block_fold(own, sh, SvMax());
    __syncthreads();
    return v;
}

template <class F>
__device__ double lc_total(const LcSpace& s, unsigned q, double* sh, F f) {
    double own = 0.0;
    for (unsigned c = threadIdx.x; c < q; c += blockDim.x)
        if (s.free[c]) own += f(c);
    double v = block_fold(own, sh, FoldAdd());
    __syncthreads();
    return v;
}

__device__ void lc_voxel(const LcJob& j, const LcSpace& s, const LcTable& t, const float2* y,
                         float2* o, ULL hw, double* sh) {
    unsigned k = j.k, q = j.q(), tid = threadIdx.x, nt = blockDim.x;
    unsigned last = 6 * k + 1 + (j.m ? 1 : 0), planes = last + 4 + (j.curve ? j.n : 0);
    for (unsigned i = tid; i < planes; i += nt) o[i * hw] = make_float2(LC_QNAN, LC_QNAN);
    __syncthreads();
    auto fail = [&](double why, unsigned iterations) {
        if (tid != 0) return;
        o[(last + 1) * hw] = make_float2(0.f, 0.f);
        o[(last + 2) * hw] = make_float2((float)why, 0.f);
        o[(last + 3) * hw] = make_float2((float)iterations, 0.f);
    };
    double own = 0.0;
    for (unsigned i = tid; i < j.n; i += nt) {
        float2 v = y[i * hw];
        double2 z = make_double2(v.x, v.y);
        s.y[i] = z;
        own = isfinite(z.x) && isfinite(z.y) ? fmax(own, hypot(z.x, z.y)) : RT_INF_D;
        if (own == RT_INF_D) break;
    }
    double peak = block_fold(own, sh, SvMax());
    __syncthreads();
    if (!(peak > 0.0) || peak == RT_INF_D) return fail(1.0, 0);
    for (unsigned i = tid; i < j.n; i += nt)
        s.y[i] = make_double2(s.y[i].x / peak, s.y[i].y / peak);
    double energy = lc_start(j, s, t, sh);
    if (!(energy > 0.0)) return fail(1.0, 0);
    double *a = s.a, *g = s.g, *an = s.an, *gn = s.gn;
    LcSpace at = s;
    double rr, smooth, prior;
    auto evaluate = [&](const double* x, double* a_, double* g_) {
        // sh[1 .. 4]: |r|^2, the smoothness and the priors at x.
        lc_assemble(j, at, t, x, a_, g_, sh + 1);
        lc_penalties(j, x, a_, g_, sh + 1, sh + 2);
    };
    auto shared = [&](double& r_, double& s_, double& p_) {
        r_ = sh[1];
        s_ = sh[2];
        p_ = sh[3];
        __syncthreads();
    };
    evaluate(at.x, a, g);
    shared(rr, smooth, prior);
    double lam = 1e-3, nu = 2.0;
    unsigned it = 0;
    bool converged = false;
    while (it < j.max_iter) {
        const double* x = at.x;
        double e = rr + smooth;
        lc_set_free(j, at, x, a, g);
        double cosine = lc_most(at, q, sh, [&](unsigned c) {
            return fabs(g[c]) / sqrt(a[(ULL)c * q + c] * e);
        });
        if (e <= 1e-24 * energy || cosine <= j.gtol) {
            converged = true;
            break;
        }
        it++;
        if (!lc_factor(at, a, q, lam, sh)) {
            lam *= nu;
            nu *= 2.0;
            continue;
        }
        double* trial = at.trial;
        for (unsigned c = tid; c < q; c += nt) trial[c] = -g[c];
        lc_solve(at, q, trial);
        for (unsigned c = tid; c < q; c += nt) {
            double v = at.free[c] ? x[c] + trial[c] : x[c];
            trial[c] = c < 3 * k ? fmin(fmax(v, lc_lower(j, c)), lc_upper(j, c)) : v;
        }
        __syncthreads();
        double small = lc_total(at, q, sh, [&](unsigned c) {
            double step = trial[c] - x[c];
            return a[(ULL)c * q + c] * step * step;
        });
        double size = lc_total(at, q, sh, [&](unsigned c) {
            return a[(ULL)c * q + c] * x[c] * x[c];
        });
        double predicted = lc_total(at, q, sh, [&](unsigned c) {
            double step = trial[c] - x[c];
            return step * (lam * a[(ULL)c * q + c] * step - g[c]);
        });
        if (sqrt(small) <= j.xtol * (sqrt(size) + j.xtol)) {
            converged = true;
            break;
        }
        double tr, ts, tp;
        evaluate(trial, an, gn);
        shared(tr, ts, tp);
        double gain = e / j.effective * (j.effective * log(e / (tr + ts)) + prior - tp);
        if (gain > 0.0) {
            double rho = predicted > 0.0 ? gain / predicted : 0.0, c = 2.0 * rho - 1.0;
            lam *= fmax(1.0 - c * c * c, 1.0 / 3.0);
            nu = 2.0;
            double* swap = a; a = an; an = swap;
            swap = g; g = gn; gn = swap;
            swap = at.x; at.x = at.trial; at.trial = swap;
            rr = tr;
            smooth = ts;
            prior = tp;
        } else {
            lam *= nu;
            nu *= 2.0;
        }
    }
    if (!converged) return fail(5.0, it);
    const double* x = at.x;
    unsigned top = 0;
    for (unsigned m = 1; m < k; m++)
        if (x[m] > x[top]) top = m;
    bool held = false;
    for (unsigned m = 0; m < k; m++)
        held |= x[m] >= LC_PRESENT * x[top] && (fabs(x[k + m]) >= j.reach || x[2 * k + m] >= j.widest);
    if (held) return fail(2.0, it);
    lc_set_free(j, at, x, a, g);
    for (unsigned c = tid; c < k; c += nt) at.free[c] = 1.0;
    __syncthreads();
    double moving = lc_total(at, q, sh, [&](unsigned) { return 1.0; });
    if (!(x[top] > 0.0) || !(rr <= j.limit * energy) || !lc_factor(at, a, q, 0.0, sh))
        return fail(3.0, it);
    double noise = rr / fmax(j.effective - moving, 1.0);
    lc_variances(at, q);
    for (unsigned c = tid; c < 3 * k; c += nt) {
        unsigned m = c % k, kind = c / k;
        double unit = kind == 0 ? peak / t.norms[m] : 1.0;
        o[c * hw] = make_float2((float)(x[c] * unit), 0.f);
        if (at.free[c])
            o[(3 * k + 3 * m + kind) * hw] = make_float2((float)(sqrt(noise * at.var[c]) * unit), 0.f);
    }
    if (tid == 0) {
        double phase = x[3 * k];
        phase -= 2.0 * LC_PI * round(phase / (2.0 * LC_PI));
        o[6 * k * hw] = make_float2((float)phase, 0.f);
        if (j.m) o[(6 * k + 1) * hw] = make_float2((float)x[3 * k + 1], 0.f);
        o[last * hw] = make_float2((float)(sqrt(rr) * peak), 0.f);
        o[(last + 1) * hw] = make_float2(1.f, 0.f);
        o[(last + 2) * hw] = make_float2(0.f, 0.f);
        o[(last + 3) * hw] = make_float2((float)it, 0.f);
    }
    if (j.curve) lc_curve(j, at, t, peak, o + (last + 4) * hw, hw);
}

// Voxel `from + blockIdx.x`, which works in part `blockIdx.x` of `work`.
extern "C" __global__ void lc_fit(const float2* y, const double* table, float2* out, double* work,
                                  unsigned long long doubles, unsigned long long from,
                                  unsigned long long hw, unsigned planes, unsigned n, unsigned skip,
                                  unsigned k, unsigned rows, unsigned m, int first,
                                  unsigned splines, unsigned shifts, double smooth, double ppm,
                                  double dt, double reach, double widest, double step,
                                  double effective, double sd_shift, double sd_width,
                                  double sd_slope, unsigned max_iter, double gtol, double xtol,
                                  double limit, unsigned curve) {
    __shared__ double sh[256];
    LcJob j = {n, skip, k, rows, m, first, splines, shifts, smooth, ppm, dt, reach, widest, step,
               effective, {sd_shift, sd_width, sd_slope}, max_iter, gtol, xtol, limit, curve};
    ULL voxel = from + blockIdx.x, item = voxel / hw, px = voxel % hw;
    LcSpace s(j, work + blockIdx.x * doubles);
    LcTable t(j, table);
    lc_voxel(j, s, t, y + item * n * hw + px, out + item * planes * hw + px, hw, sh);
}

// The Gram of a voxel's Hankel matrix: entry (a, b) = sum_p conj(x[p + a]) x[p + b], a thread an
// entry; 0 for a series that is not finite.
extern "C" __global__ void lc_hankel(const float2* y, double2* grams, unsigned n, unsigned points,
                                     unsigned window, unsigned long long hw,
                                     unsigned long long voxels) {
    ULL e = (ULL)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= (ULL)window * window) return;
    unsigned a = (unsigned)(e / window), b = (unsigned)(e % window);
    // A launch holds fewer rows of blocks than there may be voxels.
    for (ULL voxel = blockIdx.y; voxel < voxels; voxel += gridDim.y) {
        const float2* x = y + voxel / hw * n * hw + voxel % hw;
        double re = 0.0, im = 0.0;
        bool finite = true;
        for (unsigned p = 0; p < points; p++)
            finite = finite && isfinite(x[p * hw].x) && isfinite(x[p * hw].y);
        for (unsigned p = 0; finite && p + window <= points; p++) {
            float2 u = x[(p + a) * hw], v = x[(p + b) * hw];
            re += (double)u.x * v.x + (double)u.y * v.y;
            im += (double)u.x * v.y - (double)u.y * v.x;
        }
        grams[voxel * window * window + e] = make_double2(re, im);
    }
}
