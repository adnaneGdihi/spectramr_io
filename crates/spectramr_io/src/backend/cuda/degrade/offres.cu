
// ---- offres_blur_noncartesian (degrade/cuda/offres.rs): the time-segmented NUFFT stages ----
// The smooth field in the host's float32 order (smooth_field: modes from 4 uniforms each, summed
// in mode order) and its per-sample peak |f| as float bits (non-negative, so ordered as u32).
extern "C" __global__ void of_field(const float* uni, unsigned b, unsigned h, unsigned w,
                                    float maxc, const float* axes, float* f, unsigned* peak) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long hw = (unsigned long long)h * w;
    if (i >= hw * b) return;
    unsigned s = (unsigned)(i / hw);
    unsigned p = (unsigned)(i % hw);
    float y = axes[p / w], x = axes[h + p % w];
    const float pi = 3.14159265358979f, two_pi = 6.28318530717959f;
    const float* r = uni + 16 * s;
    float v = 0.f;
    for (int m = 0; m < 4; ++m) {
        float fz = __fmul_rn(__fsub_rn(__fmul_rn(2.f, r[4 * m]), 1.f), maxc);
        float fy = __fmul_rn(__fsub_rn(__fmul_rn(2.f, r[4 * m + 1]), 1.f), maxc);
        float fx = __fmul_rn(__fsub_rn(__fmul_rn(2.f, r[4 * m + 2]), 1.f), maxc);
        float ph = __fmul_rn(two_pi, r[4 * m + 3]);
        float arg = __fmul_rn(pi, __fadd_rn(__fadd_rn(__fmul_rn(fz, 0.f), __fmul_rn(fy, y)),
                                            __fmul_rn(fx, x)));
        v = __fadd_rn(v, cosf(__fadd_rn(arg, ph)));
    }
    f[i] = v;
    warp_max(peak + s, __float_as_uint(fabsf(v)));
}

// A centred unit impulse (the gain probe's image).
extern "C" __global__ void of_impulse(float2* img, unsigned h, unsigned w) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= h * w) return;
    img[p] = make_float2(p == (h / 2) * w + w / 2 ? 1.f : 0.f, 0.f);
}

// Grids (n segments x B C items, segment-major) of x exp(-i om tau_l), apodised and centred;
// phased = 0 writes the plain image (the s_0 forward) into the first B C grids.
extern "C" __global__ void of_pad(const float2* x, const float* f, const unsigned* peak,
                                  const float* tau, unsigned l0, unsigned bc, unsigned c,
                                  unsigned n0, unsigned n1, unsigned k0, unsigned k1,
                                  const float* apod0, const float* apod1, float scale,
                                  unsigned phased, float2* grid) {
    unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= k0 * k1) return;
    unsigned g = blockIdx.y, seg = l0 + g / bc, item = g % bc, s = item / c;
    unsigned r = cell / k1, cc = cell % k1;
    unsigned i0 = (r + n0 / 2) % k0, i1 = (cc + n1 / 2) % k1;
    float2 o = make_float2(0.f, 0.f);
    if (i0 < n0 && i1 < n1) {
        unsigned long long pix = (unsigned long long)i0 * n1 + i1;
        float2 v = x[(unsigned long long)item * n0 * n1 + pix];
        if (phased) {
            float top = fmaxf(__uint_as_float(peak[s]), 1.17549435e-38f);
            float om = __fmul_rn(scale, __fdiv_rn(f[(unsigned long long)s * n0 * n1 + pix], top));
            float sn, cs;
            sincosf(__fmul_rn(om, tau[seg]), &sn, &cs);
            v = make_float2(__fsub_rn(__fmul_rn(v.x, cs), __fmul_rn(v.y, -sn)),
                            __fadd_rn(__fmul_rn(v.x, -sn), __fmul_rn(v.y, cs)));
        }
        float a = apod0[i0] * apod1[i1];
        o = make_float2(v.x * a, v.y * a);
    }
    grid[(unsigned long long)g * k0 * k1 + cell] = o;
}

// Coils per thread in of_accum (ACC_ITEMS in offres.rs).
#define OF_NA 8

// One sample of up to OF_NA transformed grids (nufft_interp's order): the taps are read once, and
// each coil's sums run in that order, so every coil gets nufft_interp's bits.
__device__ void of_interp_n(const float2* g, unsigned long long cells, unsigned ni, unsigned s,
                            unsigned k0, unsigned k1, unsigned j, const unsigned* base,
                            const float* w0, const float* w1, float2* k) {
    unsigned r = base[2 * s], c0 = base[2 * s + 1];
    float ax[OF_NA], ay[OF_NA];
#pragma unroll
    for (unsigned q = 0; q < OF_NA; ++q) ax[q] = ay[q] = 0.f;
    for (unsigned a = 0; a < j; ++a) {
        unsigned long long row = (unsigned long long)r * k1;
        float px[OF_NA], py[OF_NA];
#pragma unroll
        for (unsigned q = 0; q < OF_NA; ++q) px[q] = py[q] = 0.f;
        unsigned c = c0;
        for (unsigned bb = 0; bb < j; ++bb) {
            float wb = w1[(unsigned long long)s * j + bb];
#pragma unroll
            for (unsigned q = 0; q < OF_NA; ++q) {
                if (q < ni) {
                    float2 v = g[q * cells + row + c];
                    px[q] += v.x * wb; py[q] += v.y * wb;
                }
            }
            if (++c == k1) c = 0;
        }
        float wa = w0[(unsigned long long)s * j + a];
#pragma unroll
        for (unsigned q = 0; q < OF_NA; ++q) { ax[q] += px[q] * wa; ay[q] += py[q] * wa; }
        if (++r == k0) r = 0;
    }
#pragma unroll
    for (unsigned q = 0; q < OF_NA; ++q) k[q] = make_float2(ax[q], ay[q]);
}

// acc += k w over the n segments of a chunk, in segment order, for the samples a weight
// reaches; wtab = NULL subtracts the one plain forward (acc -= k). acc is sample-major
// (acc[s bc + item]); a thread holds OF_NA coils of one sample, so its reads and writes are one
// line and of_spread reads a sample's coils as one line.
extern "C" __global__ void of_accum(const float2* grids, unsigned m, unsigned sps, unsigned k0,
                                    unsigned k1, unsigned j, const unsigned* base,
                                    const float* w0, const float* w1, const float* wtab,
                                    unsigned l0, unsigned n, unsigned bc, float2* acc) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    unsigned i0 = blockIdx.y * OF_NA, ni = min((unsigned)OF_NA, bc - i0);
    unsigned long long cells = (unsigned long long)k0 * k1;
    float2* ys = acc + (unsigned long long)s * bc + i0;
    float2 a[OF_NA], k[OF_NA];
#pragma unroll
    for (unsigned q = 0; q < OF_NA; ++q) a[q] = q < ni ? ys[q] : make_float2(0.f, 0.f);
    if (!wtab) {
        of_interp_n(grids + i0 * cells, cells, ni, s, k0, k1, j, base, w0, w1, k);
#pragma unroll
        for (unsigned q = 0; q < OF_NA; ++q)
            a[q] = make_float2(__fsub_rn(a[q].x, k[q].x), __fsub_rn(a[q].y, k[q].y));
    } else {
        unsigned p = s % sps;
        for (unsigned t = 0; t < n; ++t) {
            float wv = wtab[(unsigned long long)(l0 + t) * sps + p];
            if (wv == 0.f) continue;
            const float2* g = grids + ((unsigned long long)t * bc + i0) * cells;
            of_interp_n(g, cells, ni, s, k0, k1, j, base, w0, w1, k);
#pragma unroll
            for (unsigned q = 0; q < OF_NA; ++q)
                a[q] = make_float2(__fadd_rn(a[q].x, __fmul_rn(k[q].x, wv)),
                                   __fadd_rn(a[q].y, __fmul_rn(k[q].y, wv)));
        }
    }
#pragma unroll
    for (unsigned q = 0; q < OF_NA; ++q)
        if (q < ni) ys[q] = a[q];
}

// Coils per thread in of_spread (ITEMS in offres.rs).
#define OF_NI 16

// The weighted adjoint (nufft_spread_sorted per item): per cell, the J x J buckets that reach it
// in fixed order; each sample's taps and weight are read once and its OF_NI coils, adjacent in
// the sample-major y, from one line. Each item keeps nufft_spread_sorted's own order and
// expressions. Grid y: item groups.
extern "C" __global__ void of_spread(const float2* y, const float* weights, unsigned m,
                                     unsigned k0, unsigned k1, unsigned j, const float* w0,
                                     const float* w1, const unsigned* start,
                                     const unsigned* order, unsigned bc, float2* grid) {
    unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= k0 * k1) return;
    unsigned i0 = blockIdx.y * OF_NI, ni = bc - i0 < OF_NI ? bc - i0 : OF_NI;
    unsigned r = cell / k1, c = cell % k1;
    float ax[OF_NI], ay[OF_NI];
#pragma unroll
    for (unsigned q = 0; q < OF_NI; ++q) { ax[q] = 0.f; ay[q] = 0.f; }
    for (unsigned ta = 0; ta < j; ++ta) {
        unsigned a = j - 1 - ta, fr = (r + k0 - a) % k0;
        for (unsigned tb = 0; tb < j; ++tb) {
            unsigned b = j - 1 - tb, key = fr * k1 + (c + k1 - b) % k1;
            for (unsigned p = start[key]; p < start[key + 1]; ++p) {
                unsigned s = order[p];
                float ws = weights[s];
                float wa = w0[(unsigned long long)s * j + a], wb = w1[(unsigned long long)s * j + b];
                const float2* ys = y + (unsigned long long)s * bc + i0;
#pragma unroll
                for (unsigned q = 0; q < OF_NI; ++q) {
                    if (q >= ni) continue;
                    float2 v = ys[q];
                    v.x *= ws; v.y *= ws;
                    ax[q] += (v.x * wa) * wb;
                    ay[q] += (v.y * wa) * wb;
                }
            }
        }
    }
    unsigned long long cells = (unsigned long long)k0 * k1;
#pragma unroll
    for (unsigned q = 0; q < OF_NI; ++q)
        if (q < ni) grid[(i0 + q) * cells + cell] = make_float2(ax[q], ay[q]);
}

// out = x + crop(grid) apod / g, g the gain probe's centre value.
extern "C" __global__ void of_crop_add(const float2* grid, const float2* x, const float2* img,
                                       unsigned n0, unsigned n1, unsigned k0, unsigned k1,
                                       const float* apod0, const float* apod1, float2* out) {
    unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n0 * n1) return;
    unsigned long long item = blockIdx.y;
    unsigned i0 = p / n1, i1 = p % n1;
    unsigned r = (i0 + k0 - n0 / 2) % k0, c = (i1 + k1 - n1 / 2) % k1;
    float a = apod0[i0] * apod1[i1];
    float2 v = grid[item * k0 * k1 + (unsigned long long)r * k1 + c];
    float g = img[(n0 / 2) * n1 + n1 / 2].x;
    float2 xv = x[item * n0 * n1 + p];
    out[item * n0 * n1 + p] = make_float2(__fadd_rn(xv.x, __fdiv_rn(v.x * a, g)),
                                          __fadd_rn(xv.y, __fdiv_rn(v.y * a, g)));
}
