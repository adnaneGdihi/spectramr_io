// `ft_lm_*`: the loop of `solvers/fit/cpu_lm.rs` over the rows of `fit_lm_models.cu`. The table
// holds the lower and upper bounds, FT_LM each, then the model's constants.

// `||r||^2`, with `J^T J` (lower) and `J^T r`.
template <class M>
__device__ double ft_assemble(const M& model, const double* th, const double* z,
                              double a[FT_P][FT_P], double* g) {
    unsigned samples = model.rows() / M::R;
    double rr = 0.0, jac[2][FT_LM], value[2], carry[2] = {};
    for (int j = 0; j < M::P; j++) {
        g[j] = 0.0;
        for (int k = 0; k <= j; k++) a[j][k] = 0.0;
    }
    for (unsigned s = 0; s < samples; s++) {
        model.sample(th, s, carry, jac, value);
        for (unsigned c = 0; c < M::R; c++) {
            double r = value[c] - z[s * M::R + c];
            rr += r * r;
            for (int j = 0; j < M::P; j++) {
                g[j] += jac[c][j] * r;
                for (int k = 0; k <= j; k++) a[j][k] += jac[c][j] * jac[c][k];
            }
        }
    }
    return rr;
}

struct FtLm {
    unsigned e, max_iter, maps, variance;
    double gtol, xtol, limit, floor;
};

struct FtFound {
    double th[FT_LM], rr, a[FT_P][FT_P];
    bool converged;
    unsigned iterations;
};

template <class M>
__device__ void ft_descend(const M& model, const FtLm& job, const double* lo, const double* hi,
                           const double* z, double zz, const double* start, bool started,
                           FtFound& out) {
    const int p = M::P;
    double th[FT_LM] = {}, a[FT_P][FT_P], g[FT_P];
    for (int j = 0; j < p; j++) th[j] = min(max(start[j], lo[j]), hi[j]);
    double rr = ft_assemble(model, th, z, a, g);
    bool converged = job.max_iter == 0 && started;
    double lam = 1e-3, nu = 2.0;
    unsigned it = 0;
    while (it < job.max_iter) {
        double cosine = 0.0;
        for (int j = 0; j < p; j++) cosine = fmax(cosine, fabs(g[j]) / sqrt(a[j][j] * rr));
        if (rr <= 1e-24 * zz || cosine <= job.gtol) {
            converged = true;
            break;
        }
        it++;
        double b[FT_P][FT_P], d[FT_P], step[FT_P];
        for (int j = 0; j < p; j++)
            for (int k = 0; k <= j; k++) b[j][k] = a[j][k];
        for (int j = 0; j < p; j++) b[j][j] += lam * a[j][j];
        if (!ft_factor(b, d, p)) {
            lam *= nu;
            nu *= 2.0;
            continue;
        }
        for (int j = 0; j < p; j++) step[j] = -g[j];
        ft_sub(b, d, step, p);
        double trial[FT_LM];
        for (int j = 0; j < FT_LM; j++) trial[j] = th[j];
        for (int j = 0; j < p; j++) trial[j] = min(max(trial[j] + step[j], lo[j]), hi[j]);
        double small = 0.0, size = 0.0, predicted = 0.0;
        for (int j = 0; j < p; j++) {
            double dj = trial[j] - th[j];
            small += a[j][j] * dj * dj;
            size += a[j][j] * th[j] * th[j];
            predicted += dj * (lam * a[j][j] * dj - g[j]);
        }
        if (sqrt(small) <= job.xtol * (sqrt(size) + job.xtol)) {
            converged = true;
            break;
        }
        // The trial's normal equations are kept if it is accepted.
        double at[FT_P][FT_P], gt[FT_P];
        double next = ft_assemble(model, trial, z, at, gt);
        if (next < rr) {
            double rho = predicted > 0.0 ? (rr - next) / predicted : 0.0, c = 2.0 * rho - 1.0;
            lam *= max(1.0 - c * c * c, 1.0 / 3.0);
            nu = 2.0;
            for (int j = 0; j < p; j++) th[j] = trial[j];
            rr = next;
            for (int j = 0; j < p; j++) {
                g[j] = gt[j];
                for (int k = 0; k <= j; k++) a[j][k] = at[j][k];
            }
        } else {
            lam *= nu;
            nu *= 2.0;
        }
    }
    for (int j = 0; j < FT_LM; j++) out.th[j] = th[j];
    for (int j = 0; j < p; j++)
        for (int k = 0; k <= j; k++) out.a[j][k] = a[j][k];
    out.rr = rr;
    out.converged = converged;
    out.iterations = it;
}

__device__ void ft_lm_fail(float2* o, ULL hw, unsigned maps, double why, unsigned iterations) {
    o[(maps + 1) * hw] = make_float2(0.f, 0.f);
    o[(maps + 2) * hw] = make_float2((float)why, 0.f);
    o[(maps + 3) * hw] = make_float2((float)iterations, 0.f);
}

template <class M>
__device__ void ft_lm_voxel(M& model, const FtLm& job, const double* table,
                            const float2* y, double aux, float2* o, ULL hw) {
    const int p = M::P;
    unsigned maps = job.maps, rows = model.rows();
    unsigned planes = maps * (1 + job.variance) + 4;
    for (unsigned q = 0; q < planes; q++) o[q * hw] = FT_NAN;
    double peak = 0.0, least = 1.0e300;
    for (unsigned k = 0; k < job.e; k++) {
        float2 v = y[k * hw];
        double size = hypot((double)v.x, (double)v.y);
        peak = fmax(peak, size);
        least = fmin(least, size);
    }
    double z[FT_M];
    model.data(y, hw, z);
    double scale = 0.0;
    for (unsigned m = 0; m < rows; m++) {
        double v = fabs(z[m]);
        scale = (v != v || scale > v) ? scale : v;
    }
    if (!(least > job.floor * peak && scale > 0.0 && isfinite(scale) && isfinite(aux))) {
        ft_lm_fail(o, hw, maps, 1.0, 0);
        return;
    }
    if (!M::NORMALISE) scale = 1.0;
    double zz = 0.0;
    for (unsigned m = 0; m < rows; m++) {
        z[m] /= scale;
        zz += z[m] * z[m];
    }
    double lo[FT_LM];
    for (int j = 0; j < FT_LM; j++) lo[j] = table[j];
    model.at_voxel(aux);
    model.bounds(lo);
    const double* hi = table + FT_LM;
    double th[FT_LM] = {};
    bool started = model.start(z, th);
    FtFound best, trial;
    ft_descend(model, job, lo, hi, z, zz, th, started, best);
    unsigned n = min(model.aliases(), (unsigned)FT_ALIAS);
    // The other minima: their frequencies and residuals, for the ambiguity test.
    double seen[FT_ALIAS + 1][FT_LM], cost[FT_ALIAS + 1];
    for (int j = 0; j < FT_LM; j++) seen[0][j] = best.th[j];
    cost[0] = best.rr;
    for (unsigned i = 0; i < n; i++) {
        model.alias(z, i, th);
        ft_descend(model, job, lo, hi, z, zz, th, started, trial);
        for (int j = 0; j < FT_LM; j++) seen[i + 1][j] = trial.th[j];
        cost[i + 1] = trial.rr;
        if (trial.rr < best.rr) best = trial;
    }
    int dof = (int)rows - p;
    double within = best.rr + fmax(9.0 * best.rr / max(dof, 1), 1e-12 * zz);
    bool ambiguous = false;
    for (unsigned i = 0; i <= n; i++)
        ambiguous = ambiguous || (!model.same(seen[i], best.th) && cost[i] <= within);
    bool inside = true;
    for (int j = 0; j < p; j++) inside = inside && best.th[j] > lo[j] && best.th[j] < hi[j];
    double d[FT_P];
    bool factored = ft_factor(best.a, d, p);
    double why = !inside                      ? 2.0
                 : !best.converged            ? (job.max_iter == 0 ? 3.0 : 5.0)
                 : !factored                  ? 3.0
                 : !(best.rr <= job.limit * zz) ? 3.0
                 : ambiguous                  ? 4.0
                                              : 0.0;
    if (why != 0.0) {
        ft_lm_fail(o, hw, maps, why, best.iterations);
        return;
    }
    model.canonical(best.th);
    double value[FT_LM] = {};
    model.maps(best.th, scale, value);
    for (unsigned k = 0; k < maps; k++) o[k * hw] = make_float2((float)value[k], 0.f);
    o[maps * hw] = make_float2((float)(sqrt(best.rr) * scale), 0.f);
    o[(maps + 1) * hw] = make_float2(1.f, 0.f);
    o[(maps + 2) * hw] = make_float2(0.f, 0.f);
    o[(maps + 3) * hw] = make_float2((float)best.iterations, 0.f);
    if (!job.variance) return;
    double noise = dof == 0 ? (double)FT_QNAN : best.rr / dof;
    double cov[FT_LM][FT_P] = {};
    for (int j = 0; j < p; j++) {
        cov[j][j] = 1.0;
        ft_sub(best.a, d, cov[j], p);
        for (int k = 0; k < p; k++) cov[j][k] *= noise;
    }
    double var[FT_LM] = {};
    model.variances(best.th, cov, scale, var);
    for (unsigned k = 0; k < maps; k++) o[(maps + 4 + k) * hw] = make_float2((float)var[k], 0.f);
}

#define FT_LM_ARGS                                                                               \
    const float2 *y, const double *table, const float *aux, unsigned long long aux_len,          \
        float2 *out, unsigned e, unsigned long long hw, unsigned maps, unsigned max_iter,        \
        double gtol, double xtol, double limit, double floor_, unsigned variance, unsigned items

// A new model is its struct in `fit_lm_models.cu` and one kernel of these lines.
#define FT_LM_KERNEL(NAME, ...)                                                                  \
    extern "C" __global__ void NAME(FT_LM_ARGS) {                                                \
        ULL px = SV_E;                                                                           \
        if (px >= hw) return;                                                                    \
        FtLm job = {e, max_iter, maps, variance, gtol, xtol, limit, floor_};                     \
        const double* consts = table + 2 * FT_LM;                                                \
        auto model = __VA_ARGS__;                                                                \
        ULL planes = maps * (1 + variance) + 4;                                                  \
        SV_ITEMS(it, items) {                                                                    \
            double at = aux ? aux[(it * hw) % aux_len + px] : 1.0;                               \
            ft_lm_voxel(model, job, table, y + it * (ULL)e * hw + px, at,                        \
                        out + it * planes * hw + px, hw);                                        \
        }                                                                                        \
    }

FT_LM_KERNEL(ft_lm_r2b0, (FtR2B0{consts, e}))
FT_LM_KERNEL(ft_lm_vfa, (FtVfa{consts[0], consts + 1, e}))
FT_LM_KERNEL(ft_lm_ivim, (FtIvim{consts[0], consts[1], consts[2], consts + 3, e}))
FT_LM_KERNEL(ft_lm_tofts, (FtTofts<true>{consts[0], consts + 1, e}))
FT_LM_KERNEL(ft_lm_tofts2, (FtTofts<false>{consts[0], consts + 1, e}))
FT_LM_KERNEL(ft_lm_gamma, (FtGamma{consts + 1, e, (unsigned)consts[0]}))
FT_LM_KERNEL(ft_lm_buxton, (FtBuxton{consts, e}))
FT_LM_KERNEL(ft_lm_wassr, (FtLorentz<1>{consts, e}))
FT_LM_KERNEL(ft_lm_cest, (FtLorentz<3>{consts, e}))
