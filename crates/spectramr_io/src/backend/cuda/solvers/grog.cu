// GROG of solvers/kspace/grog: gg_move takes every sample to its grid point with the powers of the
// unit-shift operators, gg_bin averages the samples of each point in the order the host lists them.
__device__ __forceinline__ float2 gg_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ void gg_apply(const float2* a, const float2* x, float2* y, unsigned c) {
    for (unsigned i = 0; i < c; ++i) {
        float2 v = make_float2(0.f, 0.f);
        for (unsigned j = 0; j < c; ++j) {
            float2 p = gg_mul(a[i * c + j], x[j]);
            v.x += p.x;
            v.y += p.y;
        }
        y[i] = v;
    }
}

__device__ __forceinline__ void gg_raise(const float2* l, float d, float2* x, unsigned c) {
    for (unsigned i = 0; i < c; ++i) {
        float s, co, e = expf(l[i].x * d);
        sincosf(l[i].y * d, &s, &co);
        x[i] = gg_mul(x[i], make_float2(e * co, e * s));
    }
}

extern "C" __global__ void gg_move(const float2* y, const float2* shifts, const float2* operators,
                                   float2* moved, unsigned c, unsigned long long m,
                                   unsigned patterns, unsigned long long total) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    unsigned item = (unsigned)(t / m);
    unsigned long long s = t % m;
    const float2* op = operators + (unsigned long long)item * c * (3 * c + 2);
    float2 d = shifts[(patterns == 1 ? 0 : item * m) + s];
    float2 x[GG_MAXC], u[GG_MAXC];
    for (unsigned k = 0; k < c; ++k) x[k] = y[((unsigned long long)item * c + k) * m + s];
    gg_apply(op, x, u, c);
    gg_raise(op + 3 * c * c, d.y, u, c);
    gg_apply(op + c * c, u, x, c);
    gg_raise(op + 3 * c * c + c, d.x, x, c);
    gg_apply(op + 2 * c * c, x, u, c);
    for (unsigned k = 0; k < c; ++k) moved[t * c + k] = u[k];
}

extern "C" __global__ void gg_bin(const float2* moved, const unsigned* offsets,
                                  const unsigned* order, float2* out, float2* counts, unsigned c,
                                  unsigned long long m, unsigned long long hw, unsigned patterns,
                                  unsigned long long total) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    unsigned item = (unsigned)(t / hw);
    unsigned long long cell = t % hw;
    unsigned pattern = patterns == 1 ? 0 : item;
    const unsigned* at = offsets + pattern * (hw + 1) + cell;
    const unsigned* mine = order + (unsigned long long)pattern * m;
    float2 v[GG_MAXC];
    for (unsigned k = 0; k < c; ++k) v[k] = make_float2(0.f, 0.f);
    for (unsigned j = at[0]; j < at[1]; ++j) {
        const float2* p = moved + ((unsigned long long)item * m + mine[j]) * c;
        for (unsigned k = 0; k < c; ++k) {
            v[k].x += p[k].x;
            v[k].y += p[k].y;
        }
    }
    float n = (float)(at[1] - at[0]);
    counts[t] = make_float2(n, 0.f);
    if (n < 1.f) n = 1.f;
    for (unsigned k = 0; k < c; ++k)
        out[((unsigned long long)item * c + k) * hw + cell] = make_float2(v[k].x / n, v[k].y / n);
}
