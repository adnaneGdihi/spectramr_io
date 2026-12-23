// The kernels of the field lane (solvers/field/cpu.rs holds the same arithmetic): volumes
// (d, h, w) of complex64, one item per row of the grid.

__device__ __forceinline__ double sf_wrap(double v) {
    return v - 2.0 * RT_PI_D * floor((v + RT_PI_D) / (2.0 * RT_PI_D));
}
__device__ __forceinline__ double sf_arg(float2 z) { return atan2((double)z.y, (double)z.x); }
// The source index of one axis; n where it pads.
__device__ __forceinline__ unsigned sf_source(unsigned mode, unsigned q, unsigned n, unsigned pad) {
    if (mode == 0) return min(q, 2 * n - 1 - q);
    if (mode == 1) return q >= pad && q - pad < n ? q - pad : n;
    return q + pad;
}

extern "C" __global__ void sf_remap(const float2* x, float2* y, unsigned mode, unsigned fd,
                                    unsigned fh, unsigned fw, unsigned th, unsigned tw,
                                    unsigned pd, unsigned ph, unsigned pw, unsigned long long m,
                                    unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    unsigned d = (unsigned)(e / ((ULL)th * tw)), h = (unsigned)(e / tw % th),
             w = (unsigned)(e % tw);
    unsigned sd = sf_source(mode, d, fd, pd), sh = sf_source(mode, h, fh, ph),
             sw = sf_source(mode, w, fw, pw);
    bool pads = mode == 1 && (sd == fd || sh == fh || sw == fw);
    ULL from = pads ? 0 : ((ULL)sd * fh + sh) * fw + sw;
    SV_ITEMS(it, items) { y[it * n + e] = pads ? make_float2(0.f, 0.f) : x[it * m + from]; }
}

extern "C" __global__ void sf_pixel(unsigned mode, const float2* x, float2* y, const float* w,
                                    unsigned litems, unsigned lframes, unsigned long long plane,
                                    const double* s, double k, unsigned long long n,
                                    unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float2 v = x[it * n + e], r = make_float2(0.f, 0.f);
        if (mode == 0) r.x = v.x;
        else if (mode == 1) r.x = v.y;
        else if (mode == 2) {
            double sn, cs;
            sincos(k * v.x, &sn, &cs);
            r = make_float2((float)cs, (float)sn);
        } else if (mode == 3) {
            ULL p = ((ULL)(it % litems) * lframes + (e / plane) % lframes) * plane + e % plane;
            if (w[p] == 0.f) r = v;
        } else if (mode == 4) r.x = (float)sv_coef(s, k, it);
        else r.x = v.x == 0.f && v.y == 0.f ? 1.f : 0.f;
        y[it * n + e] = r;
    }
}

// phi holds sf_wrap(sf_arg(z)), an f64 in each complex64 element.
extern "C" __global__ void sf_arg_wrapped(const float2* z, double* phi, unsigned long long n,
                                          unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) { phi[it * n + e] = sf_wrap(sf_arg(z[it * n + e])); }
}

__device__ __forceinline__ double sf_diff(const double* phi, ULL v, ULL s) {
    return sf_wrap(phi[v + s] - phi[v]);
}

extern "C" __global__ void sf_div(const double* phi, float2* y, unsigned d, unsigned h, unsigned w,
                                  unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    unsigned q[3] = {(unsigned)(e / ((ULL)h * w)), (unsigned)(e / w % h), (unsigned)(e % w)};
    unsigned ext[3] = {d, h, w};
    ULL stride[3] = {(ULL)h * w, w, 1};
    SV_ITEMS(it, items) {
        const double* p = phi + it * n;
        double sum = 0.0;
        for (int a = 0; a < 3; ++a) {
            if (q[a] + 1 < ext[a]) sum -= sf_diff(p, e, stride[a]);
            if (q[a] > 0) sum += sf_diff(p, e - stride[a], stride[a]);
        }
        y[it * n + e] = make_float2((float)sum, 0.f);
    }
}

extern "C" __global__ void sf_residues(const double* phi, float2* y, unsigned d, unsigned h,
                                       unsigned w, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    unsigned q[3] = {(unsigned)(e / ((ULL)h * w)), (unsigned)(e / w % h), (unsigned)(e % w)};
    unsigned ext[3] = {d, h, w};
    ULL stride[3] = {(ULL)h * w, w, 1};
    const int faces[3][2] = {{2, 1}, {2, 0}, {1, 0}};
    SV_ITEMS(it, items) {
        const double* p = phi + it * n;
        unsigned count = 0;
        for (int f = 0; f < 3; ++f) {
            int a = faces[f][0], b = faces[f][1];
            if (q[a] + 1 >= ext[a] || q[b] + 1 >= ext[b]) continue;
            ULL sa = stride[a], sb = stride[b];
            double loop = sf_diff(p, e, sa) + sf_diff(p, e + sa, sb) - sf_diff(p, e + sb, sa) -
                          sf_diff(p, e, sb);
            count += fabs(loop) > RT_PI_D;
        }
        y[it * n + e] = make_float2((float)count, 0.f);
    }
}

extern "C" __global__ void sf_lap(const float2* z, const float2* l, float2* y,
                                  unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float2 a = z[it * n + e], b = l[it * n + e];
        double size = sv_abs(a);
        double im = (double)b.y * a.x - (double)b.x * a.y;
        y[it * n + e] = make_float2(size > 0.0 ? (float)(im / size) : 0.f, 0.f);
    }
}

extern "C" __global__ void sf_mismatch(const float2* z, const float2* theta, float2* y,
                                       unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        double sn, cs;
        sincos(sf_arg(z[it * n + e]) - (double)theta[it * n + e].x, &sn, &cs);
        y[it * n + e] = make_float2((float)cs, (float)sn);
    }
}

extern "C" __global__ void sf_congruent(const float2* z, const double* re, const double* im,
                                        float2* theta, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        double phi = sf_arg(z[it * n + e]), offset = atan2(im[it], re[it]);
        double turns = rint(((double)theta[it * n + e].x + offset - phi) / (2.0 * RT_PI_D));
        theta[it * n + e] = make_float2((float)(phi + 2.0 * RT_PI_D * turns), 0.f);
    }
}

extern "C" __global__ void sf_pack(const float2* f, const float2* l, float2* y,
                                   unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float a = f[it * n + e].x, b = l[it * n + e].x;
        y[it * n + e] = make_float2(a * b, b);
    }
}

extern "C" __global__ void sf_vsharp(const float2* conv, const float2* field, float2* left,
                                     float2* local, double inside, unsigned long long n,
                                     unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        ULL i = it * n + e;
        float2 c = conv[i];
        if (!((double)c.y > inside && left[i].x > 0.5f)) continue;
        double v = (double)field[i].x - (double)c.x / (double)c.y;
        local[i] = make_float2((float)v, 1.f);
        left[i] = make_float2(0.f, 0.f);
    }
}

__device__ __forceinline__ double sf_monomial(ULL e, unsigned d, unsigned h, unsigned w,
                                              unsigned a, unsigned b, unsigned c) {
    unsigned q[3] = {(unsigned)(e / ((ULL)h * w)), (unsigned)(e / w % h), (unsigned)(e % w)};
    unsigned ext[3] = {d, h, w}, exps[3] = {a, b, c};
    double v = 1.0;
    for (int k = 0; k < 3; ++k) {
        double t = ext[k] < 2 ? -1.0 : -1.0 + 2.0 * q[k] / (ext[k] - 1);
        for (unsigned j = 0; j < exps[k]; ++j) v *= t;
    }
    return v;
}

__device__ __forceinline__ double sf_power(unsigned q, unsigned n, unsigned e) {
    double t = n < 2 ? -1.0 : -1.0 + 2.0 * q / (n - 1), v = 1.0;
    for (unsigned j = 0; j < e; ++j) v *= t;
    return v;
}

// The moments in three sums, each in the host's order. out (items, d * h, 14): along row e, the
// sums of r^2 col^k and, from 7 on, of r^2 x col^k, k < top.
extern "C" __global__ void sf_moment_rows(const float* root, unsigned litems, unsigned lframes,
                                          const float2* x, unsigned d, unsigned h, unsigned w,
                                          unsigned top, unsigned items, double* out) {
    ULL e = SV_E, rows = (ULL)d * h, plane = (ULL)h * w;
    if (e >= rows) return;
    unsigned z = (unsigned)(e / h), y = (unsigned)(e % h);
    SV_ITEMS(it, items) {
        const float* r0 = root + ((ULL)(it % litems) * lframes + z % lframes) * plane + (ULL)y * w;
        const float2* x0 = x + (it * (ULL)d + z) * plane + (ULL)y * w;
        double s[14] = {0.0};
        for (unsigned col = 0; col < w; ++col) {
            double r = (double)r0[col] * r0[col];
            if (r == 0.0) continue;
            double rx = r * x0[col].x, t = sf_power(col, w, 1), p = 1.0;
            for (unsigned k = 0; k < top; ++k, p *= t) {
                s[k] += r * p;
                s[7 + k] += rx * p;
            }
        }
        for (unsigned k = 0; k < 14; ++k) out[(it * rows + e) * 14 + k] = s[k];
    }
}

// out (items, d, count): moment m over plane z, its powers (a, b, c) and its place among the row's
// sums in exps.
extern "C" __global__ void sf_moment_planes(const double* rows, const unsigned* exps,
                                            unsigned count, unsigned d, unsigned h, unsigned items,
                                            double* out) {
    ULL e = SV_E;
    if (e >= (ULL)d * count) return;
    unsigned z = (unsigned)(e / count), m = (unsigned)(e % count);
    const unsigned* p = exps + 4 * m;
    double za = sf_power(z, d, p[0]);
    SV_ITEMS(it, items) {
        double v = 0.0;
        for (unsigned y = 0; y < h; ++y)
            v += za * sf_power(y, h, p[1]) * rows[((it * (ULL)d + z) * h + y) * 14 + p[3] + p[2]];
        out[(it * (ULL)d + z) * count + m] = v;
    }
}

// into holds (address of an (items,) f64, moment) for each of the n outputs.
extern "C" __global__ void sf_moment_totals(const double* sums, const unsigned long long* into,
                                            unsigned n, unsigned count, unsigned d,
                                            unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    double* out = (double*)into[2 * e];
    ULL m = into[2 * e + 1];
    SV_ITEMS(it, items) {
        double v = 0.0;
        for (unsigned z = 0; z < d; ++z) v += sums[(it * (ULL)d + z) * count + m];
        out[it] = v;
    }
}

extern "C" __global__ void sf_add_monomial(const double* s, double k, float2* x, unsigned d,
                                           unsigned h, unsigned w, unsigned a, unsigned b,
                                           unsigned c, unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    double m = sf_monomial(e, d, h, w, a, b, c);
    SV_ITEMS(it, items) {
        float2 v = x[it * n + e];
        x[it * n + e] = make_float2(v.x + (float)(sv_coef(s, k, it) * m), v.y);
    }
}

/* `solvers/field/kernels.rs`, from the same per-axis tables: `e` of each axis, then the
   frequencies `f`. `_rn` keeps the compiler from fusing what the host rounds separately. */
struct SfKernel {
    const double *e[3], *f[3];
    unsigned ext[3];
    double b[3];
    unsigned tilted;
};

__device__ __forceinline__ double sf_dipole(const SfKernel& s, const unsigned* q) {
    double k2 = 0.0, along = 0.0;
    for (int a = 0; a < 3; ++a) {
        double k = s.f[a][q[a]];
        k2 = __dadd_rn(k2, __dmul_rn(k, k));
        along = __dadd_rn(along, __dmul_rn(k, s.b[a]));
    }
    return k2 > 0.0 ? __dsub_rn(1.0 / 3.0, __dmul_rn(along, along) / k2) : 0.0;
}

extern "C" __global__ void sf_kernel(unsigned mode, const double* t, unsigned d, unsigned h,
                                     unsigned w, double b0, double b1, double b2, unsigned tilted,
                                     double k, unsigned clip, float* out, unsigned long long n) {
    ULL at = SV_E;
    if (at >= n) return;
    unsigned q[3] = {(unsigned)(at / ((ULL)h * w)), (unsigned)(at / w % h), (unsigned)(at % w)};
    ULL all = (ULL)d + h + w;
    SfKernel s = {{t, t + d, t + d + h},
                  {t + all, t + all + d, t + all + d + h},
                  {d, h, w},
                  {b0, b1, b2},
                  tilted};
    float e = (float)__dadd_rn(__dadd_rn(s.e[0][q[0]], s.e[1][q[1]]), s.e[2][q[2]]);
    float inverse = e > 1e-6f ? 1.0f / e : 0.0f;
    if (mode < 3) {
        out[at] = mode == 0 ? -e : mode == 1 ? -inverse : inverse;
        return;
    }
    double v = sf_dipole(s, q);
    if (s.tilted) {
        unsigned m[3];
        for (int a = 0; a < 3; ++a) m[a] = (s.ext[a] - q[a]) % s.ext[a];
        v = __dmul_rn(0.5, __dadd_rn(v, sf_dipole(s, m)));
    }
    if (mode == 3) {
        out[at] = (float)v;
    } else if (mode == 4) {
        double sign = v > 0.0 ? 1.0 : -1.0;
        out[at] = fabs(v) >= k ? (float)(1.0 / v) : clip && v != 0.0 ? (float)(sign / k) : 0.0f;
    } else {
        double den = __dadd_rn(__dmul_rn(v, v), __dmul_rn(k, (double)e));
        out[at] = den > 0.0 ? (float)(v / den) : 0.0f;
    }
}

extern "C" __global__ void sf_ball(const double* t, unsigned d, unsigned h, unsigned w,
                                   double limit, double value, float2* x, unsigned long long n) {
    ULL at = SV_E;
    if (at >= n) return;
    double r2 = __dadd_rn(__dadd_rn(t[at / ((ULL)h * w)], t[d + at / w % h]), t[d + h + at % w]);
    x[at] = make_float2(r2 <= limit ? (float)value : 0.0f, 0.0f);
}

extern "C" __global__ void sf_real(const float2* x, float* out, unsigned long long n) {
    ULL at = SV_E;
    if (at < n) out[at] = x[at].x;
}
