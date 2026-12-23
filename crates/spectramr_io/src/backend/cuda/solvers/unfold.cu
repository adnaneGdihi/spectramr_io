// The unfolding of solvers/kspace/sense_unfold: one thread per alias set, float64 on the sets' normal
// equations (runtime/sense_normal.cuh). `stride` steps one pixel along the folded axis of length n,
// `across` one pixel along the other.
extern "C" __global__ void su_unfold(const float2* maps, const float2* y, float2* image, float2* g,
                                     unsigned c, unsigned r, unsigned q, unsigned n,
                                     unsigned long long stride, unsigned long long across,
                                     unsigned long long hw, unsigned map_items, unsigned first,
                                     unsigned long long sets, unsigned long long total) {
    unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    unsigned item = first + (unsigned)(t / sets);
    unsigned long long s = t % sets;
    unsigned folded = n / r, width = (unsigned)(sets / folded);
    unsigned long long y0 = s / width, x = s % width, origin = y0 * stride + x * across;
    dc e[SN_MAXC * SN_MAXR], tt[SN_MAXC * SN_MAXR], a[SN_MAXR * SN_MAXR], ld[SN_MAXR * SN_MAXR],
        wk[SN_MAXR * SN_MAXR], ai[SN_MAXR * SN_MAXR], u[SN_MAXC], rhs[SN_MAXR];
    const float2* s_maps = maps + (map_items == 1 ? 0 : (unsigned long long)item * c * hw);
    bool any = false;
    for (unsigned k = 0; k < c; ++k) {
        for (unsigned j = 0; j < r; ++j) {
            float2 v = s_maps[k * hw + origin + j * folded * stride];
            any = any || v.x != 0.f || v.y != 0.f;
            e[k * r + j] = dc_mk(v.x, v.y);
        }
        float2 v = y[((unsigned long long)item * c + k) * hw + origin];
        u[k] = dc_mk(v.x, v.y);
    }
    // A singular matrix needs a non-finite map: the NaN it leaves is the item's status.
    if (any) sn_normal(e, nullptr, c, r, tt, a, wk, ld, ai);
    for (unsigned j = 0; j < r; ++j) {
        rhs[j] = dc_mk(0.0, 0.0);
        for (unsigned k = 0; k < c; ++k) rhs[j] = dc_add(rhs[j], dc_mul(dc_conj(e[k * r + j]), u[k]));
    }
    for (unsigned j = 0; j < r; ++j) {
        dc v = dc_mk(0.0, 0.0);
        double g2 = 0.0;
        if (any) {
            for (unsigned k = 0; k < r; ++k) v = dc_add(v, dc_mul(ai[j * r + k], rhs[k]));
            g2 = ai[j * r + j].re * a[j * r + j].re;
        }
        // The phase of member j, exp(2 pi i q j / r), and the 1 / r of the projection.
        float cs = (float)(r * cospi(2.0 * ((q * j) % r) / r));
        float sn = (float)(r * sinpi(2.0 * ((q * j) % r) / r));
        float vr = (float)v.re, vi = (float)v.im;
        unsigned long long to = (unsigned long long)item * hw + origin + j * folded * stride;
        image[to] = make_float2(vr * cs - vi * sn, vr * sn + vi * cs);
        g[to] = make_float2((float)sqrt(g2 > 0.0 ? g2 : 0.0), 0.f);
    }
}
