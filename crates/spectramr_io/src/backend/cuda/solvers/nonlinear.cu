// The nonlinear lane's kernels.

// n elements of each item, at `from` of x's nx to `to` of y's ny.
extern "C" __global__ void nl_part(const float2* x, float2* y, ULL nx, ULL from, ULL ny, ULL to,
                                   ULL n, unsigned items) {
    ULL e = SV_E;
    SV_ITEMS(it, items) {
        if (e < n) y[it * ny + to + e] = x[it * nx + from + e];
    }
}

extern "C" __global__ void nl_rss(const float2* p, float2* x, ULL hw, unsigned divide, ULL n,
                                  unsigned items) {
    ULL e = SV_E;
    SV_ITEMS(it, items) {
        if (e >= n) return;
        float r = sqrtf(p[it * hw + e % hw].x);
        if (divide) r = r > 0.0f ? 1.0f / r : 0.0f;
        float2 v = x[it * n + e];
        x[it * n + e] = make_float2(v.x * r, v.y * r);
    }
}

extern "C" __global__ void nl_conj(const float2* x, float2* y, ULL n) {
    ULL e = SV_E;
    if (e < n) y[e] = make_float2(x[e].x, -x[e].y);
}
