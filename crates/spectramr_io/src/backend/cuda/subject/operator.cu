// OperatorConsistentAugmentation (transforms/device/operator.rs). Canonical arrays are
// (B, D, C, P, R); a key on the host side is interleaved (B, 2C, n1, n2, D), (n1, n2) = (P, R)
// for pe W and (R, P) for pe H. Every arithmetic step is the host's in its order and precision.
template <typename T> struct oc_z;
template <> struct oc_z<float> { typedef float2 Z; };
template <> struct oc_z<double> { typedef double2 Z; };
#define OC_OP(N, F, D)                                                                           \
    __device__ __forceinline__ float N(float a, float b) { return F(a, b); }                     \
    __device__ __forceinline__ double N(double a, double b) { return D(a, b); }
OC_OP(oc_mul, __fmul_rn, __dmul_rn)
OC_OP(oc_add, __fadd_rn, __dadd_rn)
OC_OP(oc_sub, __fsub_rn, __dsub_rn)
OC_OP(oc_div, __fdiv_rn, __ddiv_rn)
OC_OP(oc_hyp, hypot_cr, hypot64_cr)
template <typename T> __device__ __forceinline__ T oc_from(float v) { return (T)v; }
template <typename T> __device__ __forceinline__ T oc_from(double v) { return (T)v; }
template <typename T>
__device__ __forceinline__ T oc_from(unsigned short v) { return (T)lf_h2f(v); }

// The tio element offset of canonical (b, d, c, p, r), for channel `ch` of `chans`.
__device__ __forceinline__ u64 oc_tio(u64 b, u32 d, u32 ch, u32 p, u32 r, u32 chans, u32 n1,
                                      u32 n2, u32 nd, u32 pe) {
    u32 a1 = pe ? r : p, a2 = pe ? p : r;
    return (((b * chans + ch) * n1 + a1) * n2 + a2) * nd + d;
}
// Canonical coordinates of flat index e over (B, D, C, P, R).
__device__ __forceinline__ void oc_at(u64 e, u32 nd, u32 c, u32 p, u32 r, u64* b, u32* dd,
                                      u32* cc, u32* pp, u32* rr) {
    *rr = (u32)(e % r);
    *pp = (u32)(e / r % p);
    *cc = (u32)(e / r / p % c);
    *dd = (u32)(e / r / p / c % nd);
    *b = e / r / p / c / nd;
}
template <typename S, typename T>
__device__ void oc_canon(const S* x, typename oc_z<T>::Z* z, u32 nd, u32 c, u32 p, u32 r, u32 n1,
                         u32 n2, u32 pe, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 b;
    u32 d, cc, pp, rr;
    oc_at(e, nd, c, p, r, &b, &d, &cc, &pp, &rr);
    z[e].x = oc_from<T>(x[oc_tio(b, d, 2 * cc, pp, rr, 2 * c, n1, n2, nd, pe)]);
    z[e].y = oc_from<T>(x[oc_tio(b, d, 2 * cc + 1, pp, rr, 2 * c, n1, n2, nd, pe)]);
}
#define OC_CANON(TAG, S, T)                                                                      \
    extern "C" __global__ void oc_canon_##TAG(const S* x, typename oc_z<T>::Z* z, u32 nd, u32 c, \
                                              u32 p, u32 r, u32 n1, u32 n2, u32 pe, u64 n) {     \
        oc_canon<S, T>(x, z, nd, c, p, r, n1, n2, pe, n);                                        \
    }
OC_CANON(f4f, float, float)
OC_CANON(hf, unsigned short, float)
OC_CANON(f8f, double, float)
OC_CANON(f4d, float, double)
OC_CANON(f8d, double, double)
OC_CANON(hd, unsigned short, double)

// Maps (B, C, n1, n2, D) <-> canonical, a gather either way (`back`: canonical to tio).
template <typename M>
__device__ void oc_maps(const M* x, M* y, u32 nd, u32 c, u32 p, u32 r, u32 n1, u32 n2, u32 pe,
                        u32 back, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 b;
    u32 d, cc, pp, rr;
    oc_at(e, nd, c, p, r, &b, &d, &cc, &pp, &rr);
    u64 t = oc_tio(b, d, cc, pp, rr, c, n1, n2, nd, pe);
    if (back) y[t] = x[e];
    else y[e] = x[t];
}
// The real magnitude maps of canonical maps, written in tio order.
template <typename M, typename R>
__device__ void oc_mag(const M* x, R* y, u32 nd, u32 c, u32 p, u32 r, u32 n1, u32 n2, u32 pe,
                       u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 b;
    u32 d, cc, pp, rr;
    oc_at(e, nd, c, p, r, &b, &d, &cc, &pp, &rr);
    y[oc_tio(b, d, cc, pp, rr, c, n1, n2, nd, pe)] = oc_hyp(x[e].x, x[e].y);
}
#define OC_MAPS(TAG, M, R)                                                                       \
    extern "C" __global__ void oc_maps_##TAG(const M* x, M* y, u32 nd, u32 c, u32 p, u32 r,      \
                                             u32 n1, u32 n2, u32 pe, u32 back, u64 n) {          \
        oc_maps<M>(x, y, nd, c, p, r, n1, n2, pe, back, n);                                      \
    }                                                                                            \
    extern "C" __global__ void oc_mag_##TAG(const M* x, R* y, u32 nd, u32 c, u32 p, u32 r,       \
                                            u32 n1, u32 n2, u32 pe, u64 n) {                     \
        oc_mag<M, R>(x, y, nd, c, p, r, n1, n2, pe, n);                                          \
    }
OC_MAPS(c8, float2, float)
OC_MAPS(c16, double2, double)

// Centred FFT around cuFFT on (P, R) planes: `in` packs at the ifftshift position, `out` reads
// the fftshift position times `s`.
template <typename Z, typename T>
__device__ void oc_shift(const Z* x, Z* y, u32 p, u32 r, T s, u32 out, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u32 rr = (u32)(e % r), pp = (u32)(e / r % p);
    u64 base = e - ((u64)pp * r + rr);
    u64 o = base + (u64)((pp + p - p / 2) % p) * r + (rr + r - r / 2) % r;
    if (!out) { y[o] = x[e]; return; }
    Z v = x[o];
    v.x = oc_mul(v.x, s);
    v.y = oc_mul(v.y, s);
    y[e] = v;
}
// SENSE with the relative floor (coils/combine.rs::sense_floor_threads): coil sums in groups of
// 16, the slice peak of the denominator (a NaN wins), then num / clamp(den, floor).
template <typename T, typename M>
__device__ void oc_sums(const typename oc_z<T>::Z* img, const M* maps, u64 slice, u32 c, u64 pr,
                        u64 q, T* nre, T* nim, T* den) {
    T ar = 0, ai = 0, ad = 0;
    for (u32 g = 0; g < c; g += 16) {
        T gr = 0, gi = 0, gd = 0;
        for (u32 ch = g; ch < g + 16 && ch < c; ++ch) {
            u64 i = (slice * c + ch) * pr + q;
            T sr = (T)maps[i].x, si = (T)maps[i].y, xr = img[i].x, xi = img[i].y;
            gr = oc_add(gr, oc_add(oc_mul(sr, xr), oc_mul(si, xi)));
            gi = oc_add(gi, oc_sub(oc_mul(sr, xi), oc_mul(si, xr)));
            gd = oc_add(gd, oc_add(oc_mul(sr, sr), oc_mul(si, si)));
        }
        if (g == 0) { ar = gr; ai = gi; ad = gd; }
        else { ar = oc_add(ar, gr); ai = oc_add(ai, gi); ad = oc_add(ad, gd); }
    }
    *nre = ar; *nim = ai; *den = ad;
}
template <typename T, typename M>
__device__ void oc_den(const typename oc_z<T>::Z* img, const M* maps, T* den, u32 c, u64 pr,
                       u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    T a, b, d;
    oc_sums<T, M>(img, maps, e / pr, c, pr, e % pr, &a, &b, &d);
    den[e] = d;
}
template <typename T>
__device__ void oc_floor(const T* den, T* floor, u64 pr, T frac, T tiny) {
    __shared__ T sv[256];
    const T* a = den + (u64)blockIdx.x * pr;
    T m = -INFINITY;
    for (u64 q = threadIdx.x; q < pr; q += blockDim.x) {
        T v = a[q];
        if (m != m || v != v) m = oc_add(v, m);
        else if (v > m) m = v;
    }
    sv[threadIdx.x] = m;
    __syncthreads();
    for (u32 s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            T p = sv[threadIdx.x], q = sv[threadIdx.x + s];
            sv[threadIdx.x] = (p != p || q != q) ? oc_add(p, q) : (q > p ? q : p);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        T f = oc_mul(frac, sv[0]);
        floor[blockIdx.x] = (f != f || f >= tiny) ? f : tiny;
    }
}
template <typename T, typename M>
__device__ void oc_sense(const typename oc_z<T>::Z* img, const M* maps, const T* floor,
                         typename oc_z<T>::Z* x, u32 c, u64 pr, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    T a, b, d;
    oc_sums<T, M>(img, maps, e / pr, c, pr, e % pr, &a, &b, &d);
    T f = floor[e / pr];
    d = (d != d || f != f) ? oc_add(d, f) : (d >= f ? d : f);
    T inv = oc_div((T)1, d);
    typename oc_z<T>::Z v;
    v.x = oc_mul(a, inv);
    v.y = oc_mul(b, inv);
    x[e] = v;
}
// The group element per item (code 0 flip PE, 1 flip RO, 2 rot90, 3 shift) as a gather of
// (B, D, Cx, P, R).
template <typename E>
__device__ void oc_elem(const E* x, E* y, const int* el, u32 nd, u32 c, u32 p, u32 r, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 b;
    u32 d, cc, i, j;
    oc_at(e, nd, c, p, r, &b, &d, &cc, &i, &j);
    const int* g = el + 3 * b;
    long long si = i, sj = j;
    switch (g[0]) {
        case 0: si = p - 1 - (long long)i; break;
        case 1: sj = r - 1 - (long long)j; break;
        case 2: si = j; sj = r - 1 - (long long)i; break;
        default:
            si = (((long long)i - g[1]) % p + p) % p;
            sj = (((long long)j - g[2]) % r + r) % r;
    }
    y[e] = x[e - ((u64)i * r + j) + (u64)si * r + (u64)sj];
}
// (|k|.sum(coils) > 0) per (B, D, PR), coils in order.
template <typename T>
__device__ void oc_support(const typename oc_z<T>::Z* k, T* m, u32 c, u64 pr, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 s = e / pr, q = e % pr;
    T sum = 0;
    for (u32 ch = 0; ch < c; ++ch) {
        typename oc_z<T>::Z z = k[(s * c + ch) * pr + q];
        sum = oc_add(sum, oc_hyp(z.x, z.y));
    }
    m[e] = sum > (T)0 ? (T)1 : (T)0;
}

// y = x' S' per coil (unfused, as num_complex's product).
template <typename T, typename M>
__device__ void oc_prod(const typename oc_z<T>::Z* xa, const M* sa, typename oc_z<T>::Z* y, u32 c,
                        u64 pr, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 q = e % pr, slice = e / pr / c;
    typename oc_z<T>::Z v = xa[slice * pr + q];
    T sr = (T)sa[e].x, si = (T)sa[e].y;
    typename oc_z<T>::Z o;
    o.x = oc_sub(oc_mul(v.x, sr), oc_mul(v.y, si));
    o.y = oc_add(oc_mul(v.x, si), oc_mul(v.y, sr));
    y[e] = o;
}

__device__ __forceinline__ void oc_put(float* o, u64 i, float v) { o[i] = v; }
__device__ __forceinline__ void oc_put(float* o, u64 i, double v) { o[i] = __double2float_rn(v); }
__device__ __forceinline__ void oc_put(double* o, u64 i, double v) { o[i] = v; }
__device__ __forceinline__ void oc_put(double* o, u64 i, float v) { o[i] = (double)v; }
__device__ __forceinline__ void oc_put(unsigned short* o, u64 i, float v) { o[i] = lf_f2h(v); }
// float64 to half rounded once (f16::from_f64): round-to-odd float32 keeps the sticky bit.
__device__ __forceinline__ void oc_put(unsigned short* o, u64 i, double v) {
    float f = __double2float_rz(v);
    if (v == v && (double)f != v) f = __int_as_float(__float_as_int(f) | 1);
    o[i] = lf_f2h(v == v ? f : __double2float_rn(v));
}

// One pixel (b, d, p, r) of a key: the 2C normals of its stream, z = L w per coil (complex128,
// coils in order), y m + scale (z keep), written interleaved in tio order.
template <typename T, typename O>
__device__ void oc_out(const typename oc_z<T>::Z* y, const T* mask, const double* chol,
                       const u64* seeds, O* out, double scale, u32 nd, u32 c, u32 p, u32 r,
                       u32 n1, u32 n2, u32 pe, u32 key, u32 keys, u64 n) {
    u64 e = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    u64 pr = (u64)p * r, per = (u64)nd * c * pr;
    u32 rr = (u32)(e % r), pp = (u32)(e / r % p), d = (u32)(e / pr % nd);
    u64 b = e / pr / nd;
    u64 seed = seeds[b * keys + key];
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    // The first 64 coils' normals are kept; past them a draw is recomputed at its counter.
    double wr[64], wi[64];
    const double rt2 = 1.4142135623730951;
    u64 at0 = (u64)d * c * pr + (u64)pp * r + rr;
    for (u32 j = 0; j < c && j < 64; ++j) {
        wr[j] = __ddiv_rn(normal_f64(k0, k1, at0 + (u64)j * pr), rt2);
        wi[j] = __ddiv_rn(normal_f64(k0, k1, per + at0 + (u64)j * pr), rt2);
    }
    T m = mask[e];
    T keep = m > (T)0 ? (T)1 : (T)0;
    T s = (T)scale;
    for (u32 ci = 0; ci < c; ++ci) {
        double ar = 0.0, ai = 0.0;
        for (u32 j = 0; j < c; ++j) {
            double lr = chol[2 * ((u64)ci * c + j)], li = chol[2 * ((u64)ci * c + j) + 1];
            double xr = j < 64 ? wr[j] : __ddiv_rn(normal_f64(k0, k1, at0 + (u64)j * pr), rt2);
            u64 q = per + at0 + (u64)j * pr;
            double xi = j < 64 ? wi[j] : __ddiv_rn(normal_f64(k0, k1, q), rt2);
            ar = __dadd_rn(ar, __dsub_rn(__dmul_rn(lr, xr), __dmul_rn(li, xi)));
            ai = __dadd_rn(ai, __dadd_rn(__dmul_rn(lr, xi), __dmul_rn(li, xr)));
        }
        typename oc_z<T>::Z v = y[(((b * nd + d) * c + ci) * pr) + (u64)pp * r + rr];
        T ore = oc_add(oc_mul(v.x, m), oc_mul(s, oc_mul((T)ar, keep)));
        T oim = oc_add(oc_mul(v.y, m), oc_mul(s, oc_mul((T)ai, keep)));
        oc_put(out, oc_tio(b, d, 2 * ci, pp, rr, 2 * c, n1, n2, nd, pe), ore);
        oc_put(out, oc_tio(b, d, 2 * ci + 1, pp, rr, 2 * c, n1, n2, nd, pe), oim);
    }
}
#define OC_T(TAG, T, Z, M, MT)                                                                   \
    extern "C" __global__ void oc_den_##TAG##MT(const Z* img, const M* maps, T* den, u32 c,      \
                                                u64 pr, u64 n) {                                 \
        oc_den<T, M>(img, maps, den, c, pr, n);                                                  \
    }                                                                                            \
    extern "C" __global__ void oc_sense_##TAG##MT(const Z* img, const M* maps, const T* fl,      \
                                                  Z* x, u32 c, u64 pr, u64 n) {                  \
        oc_sense<T, M>(img, maps, fl, x, c, pr, n);                                              \
    }                                                                                            \
    extern "C" __global__ void oc_prod_##TAG##MT(const Z* xa, const M* sa, Z* y, u32 c, u64 pr,  \
                                                 u64 n) {                                        \
        oc_prod<T, M>(xa, sa, y, c, pr, n);                                                      \
    }
OC_T(f, float, float2, float2, c8)
OC_T(d, double, double2, float2, c8)
OC_T(d, double, double2, double2, c16)
#define OC_R(TAG, T)                                                                             \
    extern "C" __global__ void oc_shift_##TAG(const typename oc_z<T>::Z* x,                     \
                                              typename oc_z<T>::Z* y, u32 p, u32 r, T s, u32 out, \
                                              u64 n) {                                           \
        oc_shift<typename oc_z<T>::Z, T>(x, y, p, r, s, out, n);                                 \
    }                                                                                            \
    extern "C" __global__ void oc_floor_##TAG(const T* den, T* fl, u64 pr, T frac, T tiny) {    \
        oc_floor<T>(den, fl, pr, frac, tiny);                                                    \
    }                                                                                            \
    extern "C" __global__ void oc_support_##TAG(const typename oc_z<T>::Z* k, T* m, u32 c,      \
                                                u64 pr, u64 n) {                                 \
        oc_support<T>(k, m, c, pr, n);                                                           \
    }
OC_R(f, float)
OC_R(d, double)
#define OC_E(TAG, E)                                                                             \
    extern "C" __global__ void oc_elem_##TAG(const E* x, E* y, const int* el, u32 nd, u32 c,     \
                                             u32 p, u32 r, u64 n) {                              \
        oc_elem<E>(x, y, el, nd, c, p, r, n);                                                    \
    }
OC_E(c8, float2)
OC_E(c16, double2)
#define OC_O(TAG, T, O)                                                                          \
    extern "C" __global__ void oc_out_##TAG(const typename oc_z<T>::Z* y, const T* mask,        \
                                            const double* chol, const u64* seeds, O* out,        \
                                            double scale, u32 nd, u32 c, u32 p, u32 r, u32 n1,   \
                                            u32 n2, u32 pe, u32 key, u32 keys, u64 n) {          \
        oc_out<T, O>(y, mask, chol, seeds, out, scale, nd, c, p, r, n1, n2, pe, key, keys, n);   \
    }
OC_O(ff, float, float)
OC_O(fh, float, unsigned short)
OC_O(fd, float, double)
OC_O(df, double, float)
OC_O(dd, double, double)
OC_O(dh, double, unsigned short)
