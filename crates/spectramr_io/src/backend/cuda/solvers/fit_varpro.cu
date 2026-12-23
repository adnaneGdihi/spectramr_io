
#define FT_E 64
#define FT_GOLD 0.6180339887498949

struct FtVp {
    const double* t;
    double z[FT_E][2];
    unsigned e;
    bool constant;

    __device__ double score(const double* q, unsigned flip) const {
        double dr = 0.0, di = 0.0;
        for (unsigned k = 0; k < e; k++) {
            double s = k < flip ? -q[k] : q[k];
            dr += s * z[k][0];
            di += s * z[k][1];
        }
        return dr * dr + di * di;
    }
    __device__ void decays(double time, double* q, double& mean, double& size) const {
        mean = 0.0;
        for (unsigned k = 0; k < e; k++) mean += q[k] = exp(-t[k] / time);
        mean = constant ? mean / e : 0.0;
        size = 0.0;
        for (unsigned k = 0; k < e; k++) {
            q[k] -= mean;
            size += q[k] * q[k];
        }
    }
    __device__ double at(double time, unsigned flip) const {
        double q[FT_E], mean, size;
        decays(time, q, mean, size);
        return size > 0.0 ? score(q, flip) / size : 0.0;
    }
};

extern "C" __global__ void ft_varpro(const float2* y, const double* tables, float2* out, unsigned e,
                                     unsigned long long hw, unsigned ng, unsigned refine,
                                     unsigned constant, unsigned magnitude, unsigned polarity,
                                     unsigned look_locker, double alpha, double dof,
                                     unsigned rule, unsigned items) {
    ULL px = SV_E;
    if (px >= hw) return;
    const double *t = tables, *order = tables + e, *grid = tables + 2 * e, *bases = grid + ng;
    SV_ITEMS(it, items) {
        float2* o = out + it * 6ull * hw + px;
        for (unsigned q = 0; q < 5; q++) o[q * hw] = FT_NAN;
        o[5 * hw] = make_float2(0.f, 0.f);
        FtVp v;
        v.t = t;
        v.e = e;
        v.constant = constant != 0;
        double total = 0.0;
        for (unsigned k = 0; k < e; k++) {
            float2 s = y[it * (ULL)e * hw + (ULL)order[k] * hw + px];
            double re = s.x, im = s.y;
            v.z[k][0] = magnitude ? hypot(re, im) : re;
            v.z[k][1] = magnitude ? 0.0 : im;
            total += re * re + im * im;
        }
        if (!(total > 0.0)) continue;
        unsigned flips = polarity ? e : 1u;
        double dcs[FT_E], run_r = 0.0, run_i = 0.0;
        for (unsigned k = 0; k < e; k++) run_r += v.z[k][0], run_i += v.z[k][1];
        double flat = total - (run_r * run_r + run_i * run_i) / e;
        for (unsigned p = 0; p < flips; p++) {
            dcs[p] = constant ? (run_r * run_r + run_i * run_i) / e : 0.0;
            run_r -= 2.0 * v.z[p][0];
            run_i -= 2.0 * v.z[p][1];
        }
        double best = -1.0;
        unsigned at = 0, flip = 0;
        for (unsigned g = 0; g < ng; g++) {
            const double* q = bases + (ULL)g * e;
            double dr = 0.0, di = 0.0;
            for (unsigned k = 0; k < e; k++) dr += q[k] * v.z[k][0], di += q[k] * v.z[k][1];
            for (unsigned p = 0; p < flips; p++) {
                double score = dcs[p] + dr * dr + di * di;
                if (score > best || (score == best && p < flip)) best = score, at = g, flip = p;
                dr -= 2.0 * q[p] * v.z[p][0];
                di -= 2.0 * q[p] * v.z[p][1];
            }
        }
        double lo = grid[at > 0 ? at - 1 : 0], hi = grid[min(at + 1, ng - 1)];
        double a = hi - FT_GOLD * (hi - lo), b = lo + FT_GOLD * (hi - lo);
        double fa = v.at(a, flip), fb = v.at(b, flip);
        for (unsigned r = 0; r < refine; r++) {
            if (fa > fb) {
                hi = b, b = a, fb = fa;
                a = hi - FT_GOLD * (hi - lo);
                fa = v.at(a, flip);
            } else {
                lo = a, a = b, fa = fb;
                b = lo + FT_GOLD * (hi - lo);
                fb = v.at(b, flip);
            }
        }
        double time = refine ? 0.5 * (lo + hi) : grid[at];
        bool bound = refine ? lo == grid[0] || hi == grid[ng - 1] : at == 0 || at == ng - 1;
        double edge0 = total - dcs[flip] - v.score(bases, flip);
        double edge1 = total - dcs[flip] - v.score(bases + (ULL)(ng - 1) * e, flip);
        for (unsigned k = 0; k < flip; k++) v.z[k][0] = -v.z[k][0], v.z[k][1] = -v.z[k][1];
        double q[FT_E], mean, norm;
        v.decays(time, q, mean, norm);
        if (bound || !(norm > 0.0)) continue;
        double amp[2] = {}, sum[2] = {}, base[2] = {};
        for (unsigned k = 0; k < e; k++)
            for (int c = 0; c < 2; c++) amp[c] += q[k] * v.z[k][c], sum[c] += v.z[k][c];
        for (int c = 0; c < 2; c++) {
            amp[c] /= norm;
            if (constant) base[c] = sum[c] / e - amp[c] * mean;
        }
        double r2 = 0.0;
        for (unsigned k = 0; k < e; k++)
            for (int c = 0; c < 2; c++) {
                double d = v.z[k][c] - base[c] - amp[c] * (q[k] + mean);
                r2 += d * d;
            }
        bool known = flat - r2 > 1e-12 * total && pow(r2 / flat, 0.5 * dof) <= alpha &&
                     edge0 - r2 > 1e-12 * total && edge1 - r2 > 1e-12 * total;
        if (!known) continue;
        float2 residual = make_float2((float)sqrt(r2), 0.f);
        if (rule == 0u) {
            double power = base[0] * base[0] + base[1] * base[1];
            double ratio = -(amp[0] * base[0] + amp[1] * base[1]) / power;
            double t1 = look_locker ? time * (ratio - 1.0) : time;
            if (!(power > 0.0) || !(t1 > 0.0)) continue;
            o[0] = make_float2((float)t1, 0.f);
            o[hw] = make_float2((float)base[0], (float)base[1]);
            o[2 * hw] = make_float2((float)amp[0], (float)amp[1]);
            o[3 * hw] = make_float2((float)(ratio / 2.0), 0.f);
        } else {
            if (!(amp[0] > 0.0)) continue;
            o[0] = make_float2((float)(1.0 / time), 0.f);
            o[hw] = make_float2((float)time, 0.f);
            o[2 * hw] = make_float2((float)amp[0], 0.f);
            o[3 * hw] = make_float2((float)base[0], 0.f);
        }
        o[4 * hw] = residual;
        o[5 * hw] = make_float2(1.f, 0.f);
    }
}
