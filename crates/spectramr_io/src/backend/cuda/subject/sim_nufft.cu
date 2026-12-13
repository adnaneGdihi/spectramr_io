// NufftAdjointRecon (nufft_recon.rs): k-space gather, coordinates, ramp and Pipe-Menon DCF.
// `(2C, D1, D2)` float32 re/im channels to `(C, A S)` acquisition-major complex samples.
extern "C" __global__ void nr_gather(const float* x, float2* z, unsigned a, unsigned s,
                                     unsigned readout, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long p = (unsigned long long)a * s, c = i / p;
    unsigned q = i % p, ai = q / s, si = q % s;
    unsigned long long at = readout ? (unsigned long long)si * a + ai : q;
    z[i] = make_float2(x[2 * c * p + at], x[(2 * c + 1) * p + at]);
}
// Scaled `(k0, k1)` of a `(P, td)` trajectory, columns `c0`, `c1`, float32 products.
extern "C" __global__ void nr_coords(const float* t, unsigned td, unsigned c0, unsigned c1,
                                     float s0, float s1, unsigned p, float* k) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p) return;
    k[i] = __fmul_rn(t[(unsigned long long)i * td + c0], s0);
    k[p + i] = __fmul_rn(t[(unsigned long long)i * td + c1], s1);
}
// `ramp_dcf`: `|k|` (`1 / (2 A)` at the centre) divided by its mean; one block of 1024 threads,
// the sum in float64 over a fixed tree.
extern "C" __global__ void nr_ramp(const float* k, unsigned p, unsigned spokes, float* w) {
    __shared__ double part[1024];
    float centre = (float)(1.0 / (2.0 * (double)spokes));
    double acc = 0.0;
    for (unsigned i = threadIdx.x; i < p; i += blockDim.x) {
        float x = k[i], y = k[p + i];
        float r = __fsqrt_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)));
        float v = r > 1e-6f ? r : centre;
        w[i] = v;
        acc += (double)v;
    }
    part[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h /= 2) {
        if (threadIdx.x < h) part[threadIdx.x] += part[threadIdx.x + h];
        __syncthreads();
    }
    float mean = (float)(part[0] / (double)(p > 0 ? p : 1));
    mean = mean < 1e-12f ? 1e-12f : mean;
    for (unsigned i = threadIdx.x; i < p; i += blockDim.x) w[i] = __fdiv_rn(w[i], mean);
}
// Pipe-Menon's complex taps `w_t exp(i phi (u - first - t))` per axis, and `w = 1`.
extern "C" __global__ void nr_pm_taps(const float* k, unsigned p, unsigned j, unsigned k0,
                                      unsigned k1, unsigned even0, unsigned even1,
                                      const float* w0, const float* w1, float2* t0, float2* t1,
                                      float* w) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p) return;
    const double tau = 6.283185307179586;
    for (int ax = 0; ax < 2; ++ax) {
        unsigned big = ax ? k1 : k0;
        double phi = (ax ? even1 : even0) ? 3.141592653589793 / (double)big : 0.0;
        double u = (double)k[ax * p + i] * (double)big / tau;
        double first = floor(u - (double)j / 2.0) + 1.0;
        const float* wt = (ax ? w1 : w0) + (unsigned long long)i * j;
        float2* t = (ax ? t1 : t0) + (unsigned long long)i * j;
        for (unsigned q = 0; q < j; ++q) {
            double ph = phi * (u - first - (double)q);
            t[q] = make_float2(__fmul_rn(wt[q], (float)cos(ph)), __fmul_rn(wt[q], (float)sin(ph)));
        }
    }
    w[i] = 1.0f;
}
// One cell of `sum_j w_j conj(T0_j(a)) conj(T1_j(b))`, gathered through the plan's sorted lists.
extern "C" __global__ void nr_pm_spread(const float2* t0, const float2* t1, const float* w,
                                        unsigned k0, unsigned k1, unsigned j,
                                        const unsigned* start, const unsigned* order,
                                        float2* grid) {
    unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= k0 * k1) return;
    unsigned r = cell / k1, c = cell % k1;
    float gx = 0.f, gy = 0.f;
    for (unsigned ta = 0; ta < j; ++ta) {
        unsigned a = j - 1 - ta, fr = (r + k0 - a) % k0;
        for (unsigned tb = 0; tb < j; ++tb) {
            unsigned b = j - 1 - tb, key = fr * k1 + (c + k1 - b) % k1;
            for (unsigned q = start[key]; q < start[key + 1]; ++q) {
                unsigned s = order[q];
                float2 x = t0[(unsigned long long)s * j + a], y = t1[(unsigned long long)s * j + b];
                float vx = __fmul_rn(x.x, w[s]), vy = __fmul_rn(-x.y, w[s]);
                gx = __fadd_rn(gx, __fadd_rn(__fmul_rn(vx, y.x), __fmul_rn(vy, y.y)));
                gy = __fadd_rn(gy, __fsub_rn(__fmul_rn(vy, y.x), __fmul_rn(vx, y.y)));
            }
        }
    }
    grid[cell] = make_float2(gx, gy);
}
// `w_s /= |sum_a T0(a) sum_b grid T1(b)|` over the sample's cells, in the host's order.
extern "C" __global__ void nr_pm_gather(const float2* t0, const float2* t1, const float2* grid,
                                        const unsigned* base, unsigned p, unsigned k0,
                                        unsigned k1, unsigned j, float* w) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= p) return;
    unsigned r0 = base[2 * s], c0 = base[2 * s + 1];
    float ax = 0.f, ay = 0.f;
    for (unsigned a = 0; a < j; ++a) {
        const float2* row = grid + (unsigned long long)((r0 + a) % k0) * k1;
        float px = 0.f, py = 0.f;
        for (unsigned b = 0; b < j; ++b) {
            float2 g = row[(c0 + b) % k1], t = t1[(unsigned long long)s * j + b];
            px = __fadd_rn(px, __fsub_rn(__fmul_rn(g.x, t.x), __fmul_rn(g.y, t.y)));
            py = __fadd_rn(py, __fadd_rn(__fmul_rn(g.x, t.y), __fmul_rn(g.y, t.x)));
        }
        float2 t = t0[(unsigned long long)s * j + a];
        ax = __fadd_rn(ax, __fsub_rn(__fmul_rn(px, t.x), __fmul_rn(py, t.y)));
        ay = __fadd_rn(ay, __fadd_rn(__fmul_rn(px, t.y), __fmul_rn(py, t.x)));
    }
    w[s] = __fdiv_rn(w[s], hypot_cr(ax, ay));
}
