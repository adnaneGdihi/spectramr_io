// The LORAKS S matrix: see solvers/lowrank/mirror.rs, whose loops these are.

__device__ __forceinline__ double mr_uniform(ULL i) {
    ULL z = (i + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (double)((z ^ (z >> 31)) >> 11) * 0x1p-52 - 1.0;
}

extern "C" __global__ void mr_seed(double2* u, unsigned long long size, unsigned long long n) {
    ULL e = SV_E;
    if (e >= n) return;
    ULL k = e % size;
    u[e] = make_double2(mr_uniform(2 * k), mr_uniform(2 * k + 1));
}

// The largest coil-summed energy of one item inside a block: one thread, in setup.
extern "C" __global__ void mr_peak(const float2* x, unsigned coils, unsigned h, unsigned w,
                                   unsigned top, unsigned left, unsigned height, unsigned width,
                                   double* row, double* col) {
    if (SV_E != 0) return;
    double most = 0.0;
    unsigned at_r = h / 2, at_q = w / 2;
    bool tied = false;
    for (unsigned r = top; r < top + height; ++r) {
        for (unsigned q = left; q < left + width; ++q) {
            double e = 0.0;
            for (unsigned c = 0; c < coils; ++c) {
                float2 z = x[(ULL)c * h * w + (ULL)r * w + q];
                double re = z.x, im = z.y;
                e += re * re + im * im;
            }
            if (e > most && isfinite(e)) {
                most = e;
                at_r = r;
                at_q = q;
                tied = false;
            } else if (e == most && most > 0.0) {
                tied = true;
            }
        }
    }
    *row = tied ? -1.0 : (double)at_r;
    *col = (double)at_q;
}

// Where sample e of the planes lands when mirrored about (cr, cq); false off the grid.
__device__ __forceinline__ bool mr_opposite(ULL e, unsigned h, unsigned w, double cr, double cq,
                                            ULL* m) {
    int r = (int)(e / w % h), q = (int)(e % w);
    int mr = 2 * (int)cr - r, mq = 2 * (int)cq - q;
    if (mr < 0 || mr >= (int)h || mq < 0 || mq >= (int)w) return false;
    *m = (e - (ULL)r * w - q) + (ULL)mr * w + mq;
    return true;
}

extern "C" __global__ void mr_stack(const float2* x, unsigned long long stride,
                                    const float2* latent, const double* row, const double* col,
                                    unsigned h, unsigned w, unsigned long long n, unsigned items,
                                    float2* xs) {
    ULL e = SV_E;
    if (e >= 2 * n * items) return;
    ULL it = e / (2 * n), k = e % (2 * n), m;
    if (k < n) {
        xs[e] = x[it * stride + k];
    } else if (mr_opposite(k - n, h, w, row[it], col[it], &m)) {
        float2 v = x[it * stride + m];
        xs[e] = make_float2(v.x, -v.y);
    } else {
        xs[e] = latent[e];
    }
}

__device__ __forceinline__ unsigned mr_one(unsigned r, unsigned n, unsigned k) {
    return min(min(r + 1, k), min(n - r, n - k + 1));
}

extern "C" __global__ void mr_fold(const float2* zs, const double* row, const double* col,
                                   unsigned h, unsigned w, unsigned kh, unsigned kw,
                                   unsigned long long n, unsigned long long stride, unsigned items,
                                   float2* out) {
    ULL e = SV_E;
    if (e >= stride * items) return;
    ULL it = e / stride, j = e % stride, k = j % n, m;
    bool mirrored = j >= n, partnered = mr_opposite(k, h, w, row[it], col[it], &m);
    if (partnered && mirrored) {
        out[e] = make_float2(0.0f, 0.0f);
    } else if (partnered) {
        float a = (float)(mr_one((unsigned)(k / w % h), h, kh) * mr_one((unsigned)(k % w), w, kw));
        float b = (float)(mr_one((unsigned)(m / w % h), h, kh) * mr_one((unsigned)(m % w), w, kw));
        float2 own = zs[2 * it * n + k], other = zs[2 * it * n + n + m];
        out[e] = make_float2((own.x * a + other.x * b) / (a + b),
                             (own.y * a - other.y * b) / (a + b));
    } else {
        float2 v = zs[2 * it * n + j];
        float half = stride == 2 * n ? 0.5f : 1.0f;
        out[e] = make_float2(v.x * half, v.y * half);
    }
}
