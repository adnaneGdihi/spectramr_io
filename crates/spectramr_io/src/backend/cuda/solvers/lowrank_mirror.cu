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

__device__ __forceinline__ ULL mr_opposite(ULL e, unsigned h, unsigned w) {
    unsigned r = (unsigned)(e / w % h), q = (unsigned)(e % w);
    unsigned mr = (2 * (h / 2) + h - r) % h, mq = (2 * (w / 2) + w - q) % w;
    return (e - (ULL)r * w - q) + (ULL)mr * w + mq;
}

extern "C" __global__ void mr_stack(const float2* x, unsigned h, unsigned w, unsigned long long n,
                                    unsigned items, float2* xs) {
    ULL e = SV_E;
    if (e >= 2 * n * items) return;
    ULL it = e / (2 * n), k = e % (2 * n);
    if (k < n) {
        xs[e] = x[it * n + k];
    } else {
        float2 v = x[it * n + mr_opposite(k - n, h, w)];
        xs[e] = make_float2(v.x, -v.y);
    }
}

// One thread per (a < half, b): the pair it writes is its own.
extern "C" __global__ void mr_symmetrize(double2* gram, unsigned n, unsigned items) {
    ULL e = SV_E, half = n / 2;
    if (e >= half * n * items) return;
    ULL it = e / (half * n), a = e / n % half, b = e % n;
    double2* m = gram + it * n * n;
    ULL own = a * n + b, other = (a + half) * n + (b + half) % n;
    double2 p = m[own], q = m[other];
    double2 v = make_double2(p.x + q.x, p.y - q.y);
    m[own] = v;
    m[other] = make_double2(v.x, -v.y);
}

__device__ __forceinline__ unsigned mr_one(unsigned r, unsigned n, unsigned k) {
    return min(min(r + 1, k), min(n - r, n - k + 1));
}

extern "C" __global__ void mr_fold(const float2* zs, unsigned h, unsigned w, unsigned kh,
                                   unsigned kw, unsigned long long n, unsigned items, float2* x) {
    ULL e = SV_E;
    if (e >= n * items) return;
    ULL it = e / n, k = e % n, m = mr_opposite(k, h, w);
    float a = (float)(mr_one((unsigned)(k / w % h), h, kh) * mr_one((unsigned)(k % w), w, kw));
    float b = (float)(mr_one((unsigned)(m / w % h), h, kh) * mr_one((unsigned)(m % w), w, kw));
    float2 own = zs[2 * it * n + k], other = zs[2 * it * n + n + m];
    x[e] = make_float2((own.x * a + other.x * b) / (a + b), (own.y * a - other.y * b) / (a + b));
}
