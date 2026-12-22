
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
                                     unsigned look_locker, unsigned rule, unsigned items) {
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
        double best = -1.0;
        unsigned at = 0, flip = 0;
        for (unsigned p = 0; p < (polarity ? e : 1u); p++) {
            double dr = 0.0, di = 0.0;
            for (unsigned k = 0; k < e; k++) {
                double s = k < p ? -1.0 : 1.0;
                dr += s * v.z[k][0];
                di += s * v.z[k][1];
            }
            double dc = constant ? (dr * dr + di * di) / e : 0.0;
            for (unsigned g = 0; g < ng; g++) {
                double score = dc + v.score(bases + (ULL)g * e, p);
                if (score > best) best = score, at = g, flip = p;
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
        double time = 0.5 * (lo + hi);
        for (unsigned k = 0; k < flip; k++) v.z[k][0] = -v.z[k][0], v.z[k][1] = -v.z[k][1];
        double q[FT_E], mean, norm;
        v.decays(time, q, mean, norm);
        bool inside = time > grid[0] * (1.0 + 1e-5) && time < grid[ng - 1] * (1.0 - 1e-5);
        if (!inside || !(norm > 0.0)) continue;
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
