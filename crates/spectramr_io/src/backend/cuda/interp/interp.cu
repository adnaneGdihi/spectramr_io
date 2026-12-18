// resample:interpolate (bilinear, bicubic, nearest) and resample:grid_sample (bilinear 2-D,
// trilinear 3-D) on torch's stream: the taps and sums of runtime/interp.cuh, the host's
// kernels/interp bit for bit. Grid-stride loops over the outputs; nothing is staged.

typedef unsigned int U;
typedef unsigned long long ULL;

#define IP_FOR(o, total) \
    for (ULL o = blockIdx.x * (ULL)blockDim.x + threadIdx.x; o < (total); o += (ULL)gridDim.x * blockDim.x)

// The output element o of planes of ho x wo: column, row and plane, two divisions (32-bit while
// the index fits) where `o % wo`, `(o / wo) % ho` and `o / (wo * ho)` were three 64-bit ones.
__device__ __forceinline__ void ip_split(ULL o, U ho, U wo, U* ox, U* oy, ULL* p) {
    if (o <= 0xffffffffull) {
        U o32 = (U)o, q = o32 / wo, pl = q / ho;
        *ox = o32 - q * wo;
        *oy = q - pl * ho;
        *p = pl;
    } else {
        ULL q = o / wo, pl = q / ho;
        *ox = (U)(o - q * wo);
        *oy = (U)(q - pl * ho);
        *p = pl;
    }
}

// out[p] = interpolate(x[p], (ho, wo), "bilinear", ac) for every h x w plane p.
template <typename T>
__device__ void ip_bilinear(const T* x, T* out, U h, U w, U ho, U wo, U ac, ULL total) {
    bool small = (ULL)ho + wo <= 128;
    IP_FOR(o, total) {
        U ox, oy;
        ULL p;
        ip_split(o, ho, wo, &ox, &oy, &p);
        U y0, y1, x0, x1;
        T a0, a1, b0, b1;
        ip_lin_tap<T>(oy, h, ho, ac != 0, &y0, &y1, &a0, &a1);
        ip_lin_tap<T>(ox, w, wo, ac != 0, &x0, &x1, &b0, &b1);
        const T* r0 = x + p * h * w + (ULL)y0 * w;
        const T* r1 = x + p * h * w + (ULL)y1 * w;
        out[o] = rt_canon(ip_lerp2<T>(r0[x0], r0[x1], r1[x0], r1[x1], a0, a1, b0, b1, small));
    }
}
extern "C" __global__ void ip_bilinear_f32(const float* x, float* out, U h, U w, U ho, U wo, U ac,
                                           ULL total) {
    ip_bilinear<float>(x, out, h, w, ho, wo, ac, total);
}
extern "C" __global__ void ip_bilinear_f64(const double* x, double* out, U h, U w, U ho, U wo,
                                           U ac, ULL total) {
    ip_bilinear<double>(x, out, h, w, ho, wo, ac, total);
}

// out[p] = interpolate(x[p], (ho, wo), "bicubic", ac): the row sums of the four source rows, then
// their column sum, as the host's separable passes order them.
extern "C" __global__ void ip_bicubic_f32(const float* x, float* out, U h, U w, U ho, U wo, U ac,
                                          ULL total) {
    IP_FOR(o, total) {
        U ox, oy;
        ULL p;
        ip_split(o, ho, wo, &ox, &oy, &p);
        U ty[4], tx[4];
        float wy[4], wx[4], rows[4], vals[4];
        ip_cubic_taps(oy, h, ho, ac != 0, ty, wy);
        ip_cubic_taps(ox, w, wo, ac != 0, tx, wx);
        for (int j = 0; j < 4; ++j) {
            const float* row = x + p * h * w + (ULL)ty[j] * w;
            for (int q = 0; q < 4; ++q) vals[q] = row[tx[q]];
            rows[j] = ip_sum4f(vals, wx);
        }
        out[o] = rt_canon(ip_sum4f(rows, wy));
    }
}

// interpolate(mode="nearest") moves elements by bytes, as the host's index_select does.
struct ip_b16 {
    ULL lo, hi;
};
template <typename E>
__device__ void ip_nearest_body(const E* x, E* out, U h, U w, U ho, U wo, U dbl, ULL total) {
    bool small = (ULL)ho + wo <= 128;
    IP_FOR(o, total) {
        U ox, oy;
        ULL p;
        ip_split(o, ho, wo, &ox, &oy, &p);
        U sy = ip_nearest(oy, h, ho, small, dbl != 0), sx = ip_nearest(ox, w, wo, small, dbl != 0);
        out[o] = x[p * h * w + (ULL)sy * w + sx];
    }
}
#define IP_NEAREST(name, E)                                                                   \
    extern "C" __global__ void name(const E* x, E* out, U h, U w, U ho, U wo, U dbl,         \
                                    ULL total) {                                              \
        ip_nearest_body<E>(x, out, h, w, ho, wo, dbl, total);                                 \
    }
IP_NEAREST(ip_nearest_1, unsigned char)
IP_NEAREST(ip_nearest_2, unsigned short)
IP_NEAREST(ip_nearest_4, U)
IP_NEAREST(ip_nearest_8, ULL)
IP_NEAREST(ip_nearest_16, ip_b16)

// grid_sample 2-D: one thread per (sample, grid point), the channels in turn; x (N, C, H, W),
// grid (N, npts, 2), out (N, C, npts).
extern "C" __global__ void gs_2d_f32(const float* x, const float* grid, float* out, U c, U h, U w,
                                     ULL npts, U ac, U border, ULL total) {
    IP_FOR(o, total) {
        ULL n = o / npts, pt = o % npts;
        // The taps depend on the grid point alone: one set for every channel (gs_eval's body).
        GsTaps g = gs_taps(gs_src(grid[2 * o], w, ac, border), gs_src(grid[2 * o + 1], h, ac, border),
                           h, w);
        ULL at[4];
        for (int k = 0; k < 4; ++k)
            at[k] = (ULL)(g.iy + (k >> 1)) * w + (g.ix + (k & 1));
        for (U ci = 0; ci < c; ++ci) {
            ULL pl = n * c + ci;
            float v;
            if (g.nan) {
                v = g.nanv;
            } else {
                const float* src = x + pl * h * w;
                v = gs_mix(g, g.v[0] ? src[at[0]] : 0.0f, g.v[1] ? src[at[1]] : 0.0f,
                           g.v[2] ? src[at[2]] : 0.0f, g.v[3] ? src[at[3]] : 0.0f);
            }
            out[pl * npts + pt] = rt_canon(v);
        }
    }
}

// grid_sample 3-D (trilinear): x (N, C, D, H, W), grid (N, npts, 3) holding (x, y, z).
extern "C" __global__ void gs_3d_f32(const float* x, const float* grid, float* out, U c, U d, U h,
                                     U w, ULL npts, U ac, U border, ULL total) {
    IP_FOR(o, total) {
        ULL n = o / npts, pt = o % npts, vol = (ULL)d * h * w;
        float gx = grid[3 * o], gy = grid[3 * o + 1], gz = grid[3 * o + 2];
        for (U ci = 0; ci < c; ++ci) {
            ULL pl = n * c + ci;
            float acc[1];
            gs_tri<1>(x + pl * vol, 1, w, (ULL)h * w, w, h, d, gx, gy, gz, ac != 0, border != 0,
                      acc);
            out[pl * npts + pt] = rt_canon(acc[0]);
        }
    }
}
