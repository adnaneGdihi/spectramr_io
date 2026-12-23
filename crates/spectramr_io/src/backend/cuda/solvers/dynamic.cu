// The dynamic lane's kernels: weights |x|^p an iteration writes, and their product. An item's n
// weights are packed float32 at the start of a run of whole complex64 elements.

#define DY_STRIDE(n) (2 * (((n) + 1) / 2))

// w = (|x| / scale)^p and q = x / w; both 0 where w is below the least normal float32, whose
// inverse would overflow: solvers/dynamic/host.rs::kept.
extern "C" __global__ void dy_power(double p, const double* scale, const float2* x, float* w,
                                    float2* q, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float2 v = x[it * n + e];
        double s = scale[it], a = s > 0.0 ? sv_abs(v) * (1.0 / s) : 0.0;
        double r = p == 0.5 ? sqrt(a) : pow(a, p);
        float k = r >= 1.17549435082228751e-38 ? (float)r : 0.f, g = k > 0.f ? 1.f / k : 0.f;
        w[it * DY_STRIDE(n) + e] = k;
        q[it * n + e] = make_float2(v.x * g, v.y * g);
    }
}

// y = w x + k z
extern "C" __global__ void dy_weigh(const float* w, const float2* x, const double* ks, double kk,
                                    const float2* z, float2* y, unsigned long long n,
                                    unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float a = w[it * DY_STRIDE(n) + e], k = (float)sv_coef(ks, kk, it);
        float2 u = x[it * n + e], v = z[it * n + e];
        y[it * n + e] = make_float2(a * u.x + k * v.x, a * u.y + k * v.y);
    }
}

// w = (|x|^2 + eps)^(-1/2) (kind 0) or ^(1/4) (1), 0 in the corner of every plane.
extern "C" __global__ void dy_smooth(unsigned kind, const double* eps, unsigned h, unsigned w,
                                     unsigned ch, unsigned cw, const float2* x, float* out,
                                     unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    bool in = sv_in(e, h, w, ch, cw);
    SV_ITEMS(it, items) {
        float2 v = x[it * n + e];
        double r = sqrt((double)v.x * v.x + (double)v.y * v.y + eps[it]);
        float k = kind == 0 ? (r > 0.0 ? (float)(1.0 / r) : 0.f) : (float)sqrt(r);
        out[it * DY_STRIDE(n) + e] = in ? 0.f : k;
    }
}

// Every plane of x moved round by (dh, dw), dh < h and dw < w.
extern "C" __global__ void dy_roll(const float2* x, float2* y, unsigned h, unsigned w, unsigned dh,
                                   unsigned dw, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    unsigned plane = (unsigned)(e % ((ULL)h * w)), row = plane / w, col = plane % w;
    ULL from = e - plane + (ULL)((row + h - dh) % h) * w + (col + w - dw) % w;
    SV_ITEMS(it, items) { y[it * n + e] = x[it * n + from]; }
}

// x = z where |x| <= limit
extern "C" __global__ void dy_seed(const double* limit, const float2* z, float2* x,
                                   unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        if (sv_abs(x[it * n + e]) <= limit[it]) x[it * n + e] = z[it * n + e];
    }
}
