// The kernels of `solvers/field/regions.rs`; `solvers/field/cpu_regions.rs` holds the same
// arithmetic. A trust and a phase are an f64 in each complex64 element.

#define FR_ONE 4294967296.0

__device__ __forceinline__ double fr_wrap(double v) {
    return v - 2.0 * RT_PI_D * floor((v + RT_PI_D) / (2.0 * RT_PI_D));
}

// The region: neither the weights nor the data are 0.
struct FrRegion {
    const float2* z;
    const float* w;
    unsigned litems, lframes;
    ULL plane, n;
    __device__ __forceinline__ bool operator()(unsigned it, ULL v) const {
        ULL p = ((ULL)(it % litems) * lframes + (v / plane) % lframes) * plane + v % plane;
        float2 a = z[(ULL)it * n + v];
        return w[p] != 0.f && (a.x != 0.f || a.y != 0.f);
    }
};

extern "C" __global__ void fr_trust(unsigned rule, const float2* z, double* phi,
                                    const float* weights, unsigned litems, unsigned lframes,
                                    double* trust, unsigned d, unsigned h, unsigned w,
                                    unsigned items) {
    ULL v = SV_E, plane = (ULL)h * w, n = d * plane;
    if (v >= n) return;
    FrRegion inside = {z, weights, litems, lframes, plane, n};
    long long qz = (long long)(v / plane), qy = (long long)(v / w % h), qx = (long long)(v % w);
    SV_ITEMS(it, items) {
        double r = 0.0;
        if (inside(it, v)) {
            if (rule == 1) r = sv_abs(z[(ULL)it * n + v]);
            else {
                const double* p = phi + (ULL)it * n;
                double sum = 0.0, lines = 0.0;
                // One end of each line of the block: the offsets after (0, 0, 0).
                for (int k = 14; k < 27; k++) {
                    int dz = k / 9 - 1, dy = k / 3 % 3 - 1, dx = k % 3 - 1;
                    long long lo = min(min(qz - abs(dz), qy - abs(dy)), qx - abs(dx));
                    if (lo < 0 || qz + abs(dz) >= d || qy + abs(dy) >= h || qx + abs(dx) >= w)
                        continue;
                    long long step = dz * (long long)plane + dy * (long long)w + dx;
                    if (!inside(it, v - step) || !inside(it, v + step)) continue;
                    double bend = fr_wrap(p[v + step] - p[v]) - fr_wrap(p[v] - p[v - step]);
                    sum += bend * bend;
                    lines += 1.0;
                }
                r = lines > 0.0 ? 1.0 / sqrt(sum / lines) : 1.0 / (2.0 * RT_PI_D);
            }
        }
        trust[(ULL)it * n + v] = r;
        // Read by no other voxel, for this one lies outside.
        if (r == 0.0) phi[(ULL)it * n + v] = RT_NAN_D;
    }
}

// The next voxel along each axis, from the last axis.
struct FrPairs {
    enum { EDGES = 3 };
    const double *trust, *phi;
    ULL n;
    unsigned d, h, w;
    __device__ __forceinline__ bool end(ULL v, unsigned a, ULL* u) const {
        ULL stride = a == 0 ? 1 : a == 1 ? (ULL)w : (ULL)h * w;
        unsigned size = a == 0 ? w : a == 1 ? h : d;
        *u = v + stride;
        return v / stride % size + 1 < size;
    }
    __device__ __forceinline__ ULL key(unsigned it, ULL v, ULL u, unsigned id) const {
        double a = trust[(ULL)it * n + v], b = trust[(ULL)it * n + u];
        if (!(a > 0.0 && b > 0.0)) return 0;
        return fo_key(max(__float_as_uint((float)(a + b)), 1u), id);
    }
    __device__ __forceinline__ int turn(unsigned it, ULL v, ULL u) const {
        double x = phi[(ULL)it * n + u] - phi[(ULL)it * n + v];
        return (int)(x < -RT_PI_D) - (int)(x > RT_PI_D);
    }
};

extern "C" __global__ void fr_best(const double* trust, const double* phi, const uint2* forest,
                                   ULL* best, unsigned d, unsigned h, unsigned w, unsigned items) {
    ULL n = (ULL)d * h * w;
    fo_best(FrPairs{trust, phi, n, d, h, w}, forest, best, n, items);
}
extern "C" __global__ void fr_hook(const double* trust, const double* phi, const uint2* forest,
                                   const ULL* best, uint2* next, unsigned d, unsigned h, unsigned w,
                                   unsigned items) {
    ULL n = (ULL)d * h * w;
    fo_hook(FrPairs{trust, phi, n, d, h, w}, forest, best, next, n, items);
}

// The phases in fixed point, the turns and the voxels of each tree, at its root.
extern "C" __global__ void fr_sums(const double* phi, const uint2* forest, long long* phase,
                                   long long* turns, long long* count, unsigned long long n,
                                   unsigned items) {
    ULL v = SV_E;
    if (v >= n) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * n;
        uint2 f = forest[at + v];
        atomicAdd((ULL*)phase + at + f.x, (ULL)llrint(phi[at + v] * FR_ONE));
        atomicAdd((ULL*)turns + at + f.x, (ULL)(long long)(int)f.y);
        atomicAdd((ULL*)count + at + f.x, 1ull);
    }
}

extern "C" __global__ void fr_turn(const double* trust, const double* phi, const uint2* forest,
                                   const long long* phase, const long long* turns,
                                   const long long* count, float2* theta, unsigned long long n,
                                   unsigned items) {
    ULL v = SV_E;
    if (v >= n) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * n;
        uint2 f = forest[at + v];
        ULL r = at + f.x;
        double mean = ((double)phase[r] / FR_ONE / (2.0 * RT_PI_D) + (double)turns[r]) /
                      (double)count[r];
        double t = phi[at + v] + 2.0 * RT_PI_D * ((double)(int)f.y - rint(mean));
        theta[at + v] = make_float2(trust[at + v] > 0.0 ? (float)t : 0.f, 0.f);
    }
}

// The roots, and the next neighbours that the turns leave more than half a turn away.
extern "C" __global__ void fr_marks(const double* trust, const double* phi, const uint2* forest,
                                    float2* roots, float2* breaks, unsigned d, unsigned h,
                                    unsigned w, unsigned items) {
    ULL v = SV_E, n = (ULL)d * h * w;
    if (v >= n) return;
    FrPairs pairs = {trust, phi, n, d, h, w};
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * n;
        bool inside = trust[at + v] > 0.0;
        float broken = 0.f;
        for (unsigned a = 0; inside && a < FrPairs::EDGES; a++) {
            ULL u;
            if (!pairs.end(v, a, &u) || !(trust[at + u] > 0.0)) continue;
            if ((int)(forest[at + u].y - forest[at + v].y) != pairs.turn(it, v, u)) broken += 1.f;
        }
        roots[at + v] = make_float2(inside && forest[at + v].x == v ? 1.f : 0.f, 0.f);
        breaks[at + v] = make_float2(broken, 0.f);
    }
}
