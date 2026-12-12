
// ---- offres_blur_noncartesian (degrade/cuda/offres.rs): the time-segmented NUFFT stages ----
// The smooth field as smooth_field computes it: modes from 4 uniforms each in float32, each
// mode's cosine by float64 angle addition through rt_sincos_d (the host's sincos_f64), rounded
// once and summed in mode order; its per-sample peak |f| as float bits (ordered as u32).
extern "C" __global__ void of_field(const float* uni, unsigned b, unsigned h, unsigned w,
                                    float maxc, const float* axes, float* f, unsigned* peak) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long hw = (unsigned long long)h * w;
    if (i >= hw * b) return;
    unsigned s = (unsigned)(i / hw);
    unsigned p = (unsigned)(i % hw);
    double y = (double)axes[p / w], x = (double)axes[h + p % w];
    const double pi = (double)3.14159265358979f;
    const float two_pi = 6.28318530717959f;
    const float* r = uni + 16 * s;
    float v = 0.f;
    for (int m = 0; m < 4; ++m) {
        float fy = __fmul_rn(__fsub_rn(__fmul_rn(2.f, r[4 * m + 1]), 1.f), maxc);
        float fx = __fmul_rn(__fsub_rn(__fmul_rn(2.f, r[4 * m + 2]), 1.f), maxc);
        float ph = __fmul_rn(two_pi, r[4 * m + 3]);
        double sa, ca, sb, cb;
        rt_sincos_d(__dmul_rn(pi, __dmul_rn((double)fx, x)), &sa, &ca);
        rt_sincos_d(__dadd_rn(__dmul_rn(pi, __dmul_rn((double)fy, y)), (double)ph), &sb, &cb);
        v = __fadd_rn(v, __double2float_rn(__dsub_rn(__dmul_rn(ca, cb), __dmul_rn(sa, sb))));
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

// One sample of a transformed grid (nufft_interp's order).
__device__ float2 of_interp(const float2* g, unsigned s, unsigned k0, unsigned k1, unsigned j,
                            const unsigned* base, const float* w0, const float* w1) {
    unsigned r = base[2 * s], c0 = base[2 * s + 1];
    float ax = 0.f, ay = 0.f;
    for (unsigned a = 0; a < j; ++a) {
        const float2* row = g + (unsigned long long)r * k1;
        float px = 0.f, py = 0.f;
        unsigned c = c0;
        for (unsigned bb = 0; bb < j; ++bb) {
            float wb = w1[(unsigned long long)s * j + bb];
            float2 v = row[c];
            px += v.x * wb; py += v.y * wb;
            if (++c == k1) c = 0;
        }
        float wa = w0[(unsigned long long)s * j + a];
        ax += px * wa; ay += py * wa;
        if (++r == k0) r = 0;
    }
    return make_float2(ax, ay);
}

// acc += k w over the n segments of a chunk, in segment order, for the samples a weight
// reaches; wtab = NULL subtracts the one plain forward (acc -= k).
extern "C" __global__ void of_accum(const float2* grids, unsigned m, unsigned sps, unsigned k0,
                                    unsigned k1, unsigned j, const unsigned* base,
                                    const float* w0, const float* w1, const float* wtab,
                                    unsigned l0, unsigned n, unsigned bc, float2* acc) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    unsigned item = blockIdx.y;
    unsigned long long cells = (unsigned long long)k0 * k1;
    float2 a = acc[(unsigned long long)item * m + s];
    if (!wtab) {
        float2 k = of_interp(grids + item * cells, s, k0, k1, j, base, w0, w1);
        a = make_float2(__fsub_rn(a.x, k.x), __fsub_rn(a.y, k.y));
    } else {
        unsigned p = s % sps;
        for (unsigned t = 0; t < n; ++t) {
            float wv = wtab[(unsigned long long)(l0 + t) * sps + p];
            if (wv == 0.f) continue;
            const float2* g = grids + ((unsigned long long)t * bc + item) * cells;
            float2 k = of_interp(g, s, k0, k1, j, base, w0, w1);
            a = make_float2(__fadd_rn(a.x, __fmul_rn(k.x, wv)), __fadd_rn(a.y, __fmul_rn(k.y, wv)));
        }
    }
    acc[(unsigned long long)item * m + s] = a;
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
