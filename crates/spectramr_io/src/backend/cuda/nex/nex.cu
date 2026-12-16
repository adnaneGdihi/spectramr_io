// The registered NEX average of one repetition group on the device (kernels/repetition/nex.rs):
// the cross-power and the sub-pixel peak search of the shift estimator (register.rs), the phase-ramp
// translation (shift.rs::shift_kspace) and the phase-aligned mean (repetition/mod.rs). The
// float64 products the host forms are formed in the host's order with unfused IEEE operations, so
// the cross-power and the translation are the host's bit for bit; the cuFFT surface, the block
// reductions and the device sin/cos are allclose.
typedef unsigned int u32;
typedef unsigned long long u64;
#define PI_D 3.14159265358979323846

// True when (a, ia) precedes (b, ib) as torch.argmax picks: a NaN wins, the first of equals wins.
template <typename T>
__device__ __forceinline__ bool better(T a, u32 ia, T b, u32 ib) {
    bool an = a != a, bn = b != b;
    if (an != bn) return an;
    if (an) return ia < ib;
    if (a != b) return a > b;
    return ia < ib;
}

#define ARGMAX_KERNEL(NAME, T)                                                                   \
    extern "C" __global__ void NAME(const T* v, u32 n, int* out, u32 slot) {                      \
        __shared__ T sv[256];                                                                    \
        __shared__ u32 si[256];                                                                  \
        u32 t = threadIdx.x;                                                                     \
        T bv = (T)0;                                                                             \
        u32 bi = 0xffffffffu;                                                                    \
        for (u32 i = t; i < n; i += 256) {                                                       \
            T x = v[i];                                                                          \
            if (bi == 0xffffffffu || better<T>(x, i, bv, bi)) { bv = x; bi = i; }                \
        }                                                                                        \
        sv[t] = bv;                                                                              \
        si[t] = bi;                                                                              \
        __syncthreads();                                                                         \
        for (u32 s = 128; s > 0; s >>= 1) {                                                      \
            if (t < s && si[t + s] != 0xffffffffu &&                                             \
                (si[t] == 0xffffffffu || better<T>(sv[t + s], si[t + s], sv[t], si[t]))) {       \
                sv[t] = sv[t + s];                                                               \
                si[t] = si[t + s];                                                               \
            }                                                                                    \
            __syncthreads();                                                                     \
        }                                                                                        \
        if (t == 0) out[slot] = (int)si[0];                                                      \
    }
ARGMAX_KERNEL(nx_argmax_f32, float)
ARGMAX_KERNEL(nx_argmax_f64, double)

// p[i] = sum over the window slices of ref * conj(mov), float64, per (coil, y, x) element i.
extern "C" __global__ void nx_cross(const float2* ref, const float2* mov, double2* p, u32 slices,
                                    u64 slice_len) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < slice_len;
         i += (u64)gridDim.x * blockDim.x) {
        double re = 0.0, im = 0.0;
        for (u32 s = 0; s < slices; ++s) {
            float2 a = ref[(u64)s * slice_len + i], b = mov[(u64)s * slice_len + i];
            double ar = a.x, ai = a.y, br = b.x, bi = b.y;
            re = __dadd_rn(re, __dsub_rn(__dmul_rn(ar, br), __dmul_rn(ai, -bi)));
            im = __dadd_rn(im, __dadd_rn(__dmul_rn(ar, -bi), __dmul_rn(ai, br)));
        }
        p[i] = make_double2(re, im);
    }
}

// buf = ifftshift of p, rounded to complex64 (the input of the inverse transform).
extern "C" __global__ void nx_prep(const double2* p, float2* buf, u32 c, u32 h, u32 w) {
    u64 total = (u64)c * h * w;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total;
         o += (u64)gridDim.x * blockDim.x) {
        u32 x = (u32)(o % w);
        u64 q = o / w;
        u32 y = (u32)(q % h);
        u64 ci = q / h;
        double2 v = p[(ci * h + (y + h / 2) % h) * w + (x + w / 2) % w];
        buf[o] = make_float2((float)v.x, (float)v.y);
    }
}

// surf[y, x] = sum over coils of |fftshift(buf)[y, x]| * scale: the coarse correlation surface.
extern "C" __global__ void nx_surface(const float2* buf, float* surf, u32 c, u32 h, u32 w,
                                      float scale) {
    u64 total = (u64)h * w;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total;
         o += (u64)gridDim.x * blockDim.x) {
        u32 x = (u32)(o % w), y = (u32)(o / w);
        u32 sy = (y + h - h / 2) % h, sx = (x + w - w / 2) % w;
        float acc = 0.0f;
        for (u32 ci = 0; ci < c; ++ci) {
            float2 v = buf[((u64)ci * h + sy) * w + sx];
            acc = __fadd_rn(acc, hypot_cr(__fmul_rn(v.x, scale), __fmul_rn(v.y, scale)));
        }
        surf[o] = acc;
    }
}

// t[g, k] = exp(2 pi i (coarse + grid[g]) f[k]) along one axis (0: rows, 1: columns), the coarse
// peak read from pk[0].
extern "C" __global__ void nx_table(const int* pk, double2* t, u32 h, u32 w, u32 region, u32 up,
                                    u32 axis) {
    u32 n = axis == 0 ? h : w;
    int idx = pk[0];
    double coarse = axis == 0 ? (double)(idx / (int)w) - (double)(h / 2)
                              : (double)(idx % (int)w) - (double)(w / 2);
    u64 total = (u64)region * n;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total;
         o += (u64)gridDim.x * blockDim.x) {
        u32 k = (u32)(o % n), g = (u32)(o / n);
        double grid = ((double)g - (double)(region / 2)) / (double)up;
        double fk = ((double)k - (double)(n / 2)) / (double)n;
        double phi = 2.0 * PI_D * (coarse + grid) * fk;
        double sn, cs;
        sincos(phi, &sn, &cs);
        t[o] = make_double2(cs, sn);
    }
}

// t1[ci, s, x] = sum_y ty[s, y] p[ci, y, x]
extern "C" __global__ void nx_mixrows(const double2* p, const double2* ty, double2* t1, u32 c,
                                      u32 h, u32 w, u32 region) {
    u64 total = (u64)c * region * w;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total;
         o += (u64)gridDim.x * blockDim.x) {
        u32 x = (u32)(o % w);
        u64 q = o / w;
        u32 s = (u32)(q % region);
        u64 ci = q / region;
        double re = 0.0, im = 0.0;
        for (u32 y = 0; y < h; ++y) {
            double2 e = ty[(u64)s * h + y], v = p[(ci * h + y) * w + x];
            re += e.x * v.x - e.y * v.y;
            im += e.x * v.y + e.y * v.x;
        }
        t1[o] = make_double2(re, im);
    }
}

// t2[ci, xi, yi] = sum_x tx[xi, x] t1[ci, yi, x]
extern "C" __global__ void nx_mixcols(const double2* t1, const double2* tx, double2* t2, u32 c,
                                      u32 w, u32 region) {
    u64 total = (u64)c * region * region;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total;
         o += (u64)gridDim.x * blockDim.x) {
        u32 yi = (u32)(o % region);
        u64 q = o / region;
        u32 xi = (u32)(q % region);
        u64 ci = q / region;
        double re = 0.0, im = 0.0;
        for (u32 x = 0; x < w; ++x) {
            double2 e = tx[(u64)xi * w + x], v = t1[(ci * region + yi) * w + x];
            re += e.x * v.x - e.y * v.y;
            im += e.x * v.y + e.y * v.x;
        }
        t2[o] = make_double2(re, im);
    }
}

// fine[yi, xi] = sum over coils of |t2[ci, xi, yi]|, in coil order.
extern "C" __global__ void nx_fine(const double2* t2, double* fine, u32 c, u32 region) {
    u64 total = (u64)region * region;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total;
         o += (u64)gridDim.x * blockDim.x) {
        u32 xi = (u32)(o % region), yi = (u32)(o / region);
        double acc = 0.0;
        for (u32 ci = 0; ci < c; ++ci) {
            double2 z = t2[((u64)ci * region + xi) * region + yi];
            acc += hypot(z.x, z.y);
        }
        fine[o] = acc;
    }
}

// shifts[j] = -(coarse + grid[fine peak]) from the two peaks pk[0] (coarse) and pk[1] (fine).
extern "C" __global__ void nx_commit(const int* pk, double* shifts, u32 j, u32 h, u32 w,
                                     u32 region, u32 up) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int ci = pk[0], fi = pk[1];
    double cy = (double)(ci / (int)w) - (double)(h / 2);
    double cx = (double)(ci % (int)w) - (double)(w / 2);
    double gy = ((double)(fi / (int)region) - (double)(region / 2)) / (double)up;
    double gx = ((double)(fi % (int)region) - (double)(region / 2)) / (double)up;
    shifts[2 * j] = -(cy + gy);
    shifts[2 * j + 1] = -(cx + gx);
}

// out = in translated by (shifts[a] - shifts[j]) on every (H, W) plane (a: the anchor): the phase
// ramp of shift_kspace, built per pixel in float64 and rounded to float32 once.
extern "C" __global__ void nx_register(const float2* in, float2* out, const double* shifts, u32 a,
                                       u32 j, u32 planes, u32 h, u32 w) {
    u64 plane = (u64)h * w;
    double dy = __dsub_rn(shifts[2 * a], shifts[2 * j]);
    double dx = __dsub_rn(shifts[2 * a + 1], shifts[2 * j + 1]);
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < plane;
         i += (u64)gridDim.x * blockDim.x) {
        if (dy == 0.0 && dx == 0.0) {
            for (u32 p = 0; p < planes; ++p) out[p * plane + i] = in[p * plane + i];
            continue;
        }
        double fy = ((double)(i / w) - (double)(h / 2)) / (double)h;
        double fx = ((double)(i % w) - (double)(w / 2)) / (double)w;
        double phi = __dmul_rn(-2.0 * PI_D, __dadd_rn(__dmul_rn(fy, dy), __dmul_rn(fx, dx)));
        double sn, cs;
        sincos(phi, &sn, &cs);
        float rc = (float)cs, rs = (float)sn;
        for (u32 p = 0; p < planes; ++p) {
            float2 z = in[p * plane + i];
            out[p * plane + i] = make_float2(__fsub_rn(__fmul_rn(z.x, rc), __fmul_rn(z.y, rs)),
                                             __fadd_rn(__fmul_rn(z.x, rs), __fmul_rn(z.y, rc)));
        }
    }
}

// rot[j, plane] = (cos t, -sin t) of t = angle(sum rep conj(anchor)) over one (coil, slice) plane,
// the sum in float64. One block per plane.
extern "C" __global__ void nx_inner(const float2* rep, const float2* anchor, float2* rot, u32 j,
                                    u32 plane) {
    __shared__ double sr[256], si[256];
    u64 pl = blockIdx.x;
    const float2* a = rep + pl * plane;
    const float2* b = anchor + pl * plane;
    double re = 0.0, im = 0.0;
    for (u32 i = threadIdx.x; i < plane; i += blockDim.x) {
        double ar = a[i].x, ai = a[i].y, br = b[i].x, bi = b[i].y;
        re = __dadd_rn(re, __dadd_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi)));
        im = __dadd_rn(im, __dsub_rn(__dmul_rn(ai, br), __dmul_rn(ar, bi)));
    }
    sr[threadIdx.x] = re;
    si[threadIdx.x] = im;
    __syncthreads();
    for (u32 s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sr[threadIdx.x] += sr[threadIdx.x + s];
            si[threadIdx.x] += si[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double theta = atan2(si[0], sr[0]);
        rot[(u64)j * gridDim.x + pl] = make_float2((float)cos(theta), (float)(-sin(theta)));
    }
}

// out = (sum_j rotate(rep_j, rot[j, plane])) * k, in repetition order; ptrs[j] is rep_j. With
// align == 0 the repetitions are summed as they are (complex_mean).
extern "C" __global__ void nx_mean(const u64* ptrs, const float2* rot, float2* out, u32 n,
                                   u32 planes, u32 plane, float k, u32 align) {
    u64 total = (u64)planes * plane;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total;
         o += (u64)gridDim.x * blockDim.x) {
        u64 pl = o / plane;
        float ax = 0.0f, ay = 0.0f;
        for (u32 j = 0; j < n; ++j) {
            float2 z = ((const float2*)ptrs[j])[o], q = rot[(u64)j * planes + pl];
            float re = z.x, im = z.y;
            if (align) {
                re = __fsub_rn(__fmul_rn(z.x, q.x), __fmul_rn(z.y, q.y));
                im = __fadd_rn(__fmul_rn(z.x, q.y), __fmul_rn(z.y, q.x));
            }
            if (j == 0) { ax = re; ay = im; }
            else { ax = __fadd_rn(ax, re); ay = __fadd_rn(ay, im); }
        }
        out[o] = make_float2(__fmul_rn(ax, k), __fmul_rn(ay, k));
    }
}
