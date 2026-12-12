// CoilWhitening: kernels/linalg/zca.rs per item on one thread (the covariance read as the host's
// `covariance()` widens it, the Hermitian, positive-definite and condition checks as status
// codes), the whitener narrowed to complex64; then y = W x along the coil axis summed in coil
// order (kernels/linalg/mix.rs), the unit-RSS maps, their magnitude and the kept identity.
#define WH_ASYM 1
#define WH_NOT_PD 2
#define WH_CONDITION 3
#define WH_EMPTY 6

__device__ double2 wh_cov(const void* cov, unsigned kind, u64 i) {
    if (kind == 0) return make_double2((double)((const float*)cov)[i], 0.0);
    if (kind == 1) return make_double2(((const double*)cov)[i], 0.0);
    if (kind == 2) { float2 z = ((const float2*)cov)[i]; return make_double2((double)z.x, (double)z.y); }
    return ((const double2*)cov)[i];
}

// One thread per item. cov: (B, n, n) of `kind`, or the committed n x n complex128 when
// `shared`; keep: (B, n) bytes or null; scratch: per item `wh_words(n)` double2.
// Writes the narrowed whitener (B, n, n) complex64 and unwhitener (B, n, n) complex64.
extern "C" __global__ void wh_zca(const void* cov, unsigned kind, unsigned shared,
                                  const unsigned char* keep, unsigned b, unsigned n, double eps,
                                  double2* scratch, float2* whiten, float2* unwhiten, int* status,
                                  double* aux) {
    unsigned item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= b) return;
    u64 nn = (u64)n * n, base = shared ? 0 : item * nn;
    double2* s = scratch + item * (6 * nn + 3 * n);
    double2 *block = s, *sym = s + nn, *v = s + 2 * nn, *bm = s + 3 * nn, *u = s + 4 * nn;
    double2* p = u + n;
    double* w = (double*)(p + n);
    double* e = w + n;
    double* root = e + n;
    int* idx = (int*)(root + n);
    float2* wo = whiten + item * nn;
    float2* uo = unwhiten + item * nn;
    for (u64 t = 0; t < nn; ++t) { wo[t] = make_float2(0.f, 0.f); uo[t] = make_float2(0.f, 0.f); }
    int m = 0;
    for (unsigned i = 0; i < n; ++i)
        if (!keep || keep[(u64)item * n + i]) idx[m++] = (int)i;
    if (m == 0) { status[item] = WH_EMPTY; return; }
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) block[i * m + j] = wh_cov(cov, kind, base + (u64)idx[i] * n + idx[j]);
    double asym = 0.0, big = 0.0;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            asym = fmax(asym, cabs64(csub(block[i * m + j], cconj(block[j * m + i]))));
            big = fmax(big, cabs64(block[i * m + j]));
        }
    if (asym > 100.0 * eps * big) { status[item] = WH_ASYM; return; }
    for (int t = 0; t < m * m; ++t) sym[t] = cs(cadd(block[t], cconj(block[(t % m) * m + t / m])), 0.5);
    Eg g = {bm, u, p, 0, e, 0, 1, m};
    int bad = eg_run(g, sym, 1, w, v);
    if (bad) { status[item] = 3 + bad; return; }
    double low = w[0], high = w[m - 1];
    if (low <= 0.0) { status[item] = WH_NOT_PD; aux[2 * item] = low; return; }
    if (high / low > 1e6) { status[item] = WH_CONDITION; aux[2 * item] = high / low; return; }
    for (int t = 0; t < m; ++t) root[t] = __dsqrt_rn(w[t]);
    for (int a = 0; a < m; ++a)
        for (int c = 0; c < m; ++c) {
            double2 sw = cz(), su = cz();
            for (int t = 0; t < m; ++t) {
                double2 outer = cmul(v[a * m + t], cconj(v[c * m + t]));
                sw = cadd(sw, cdivr(outer, root[t]));
                su = cadd(su, cs(outer, root[t]));
            }
            u64 o = (u64)idx[a] * n + idx[c];
            wo[o] = make_float2(__double2float_rn(sw.x), __double2float_rn(sw.y));
            uo[o] = make_float2(__double2float_rn(su.x), __double2float_rn(su.y));
        }
    status[item] = 0;
}

// y[item, k, q] = sum_ch W[item, k, ch] x[item, ch, q]; complex elements, or interleaved
// (Re, Im) planes (`pairs`). One thread per (item, k, q).
template <typename R>
__device__ void wh_mix(const R* x, R* y, const float2* wm, unsigned b, unsigned n, u64 post,
                       bool pairs) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * n * post) return;
    u64 q = t % post, r = t / post;
    unsigned k = (unsigned)(r % n), item = (unsigned)(r / n);
    const float2* wk = wm + ((u64)item * n + k) * n;
    R re = 0, im = 0;
    for (unsigned ch = 0; ch < n; ++ch) {
        R zr = (R)wk[ch].x, zi = (R)wk[ch].y, xr, xi;
        if (pairs) {
            xr = x[(((u64)item * n + ch) * 2) * post + q];
            xi = x[(((u64)item * n + ch) * 2 + 1) * post + q];
        } else {
            xr = x[(((u64)item * n + ch) * post + q) * 2];
            xi = x[(((u64)item * n + ch) * post + q) * 2 + 1];
        }
        re = xn_add(re, xn_sub(xn_mul(zr, xr), xn_mul(zi, xi)));
        im = xn_add(im, xn_add(xn_mul(zr, xi), xn_mul(zi, xr)));
    }
    if (pairs) {
        y[(((u64)item * n + k) * 2) * post + q] = re;
        y[(((u64)item * n + k) * 2 + 1) * post + q] = im;
    } else {
        y[(((u64)item * n + k) * post + q) * 2] = re;
        y[(((u64)item * n + k) * post + q) * 2 + 1] = im;
    }
}
extern "C" __global__ void wh_mix_f4(const float* x, float* y, const float2* wm, unsigned b,
                                     unsigned n, u64 post, unsigned pairs) {
    wh_mix<float>(x, y, wm, b, n, post, pairs != 0);
}
extern "C" __global__ void wh_mix_f8(const double* x, double* y, const float2* wm, unsigned b,
                                     unsigned n, u64 post, unsigned pairs) {
    wh_mix<double>(x, y, wm, b, n, post, pairs != 0);
}

// The identity (B, n, n) in the covariance's dtype, zero on dropped coils.
extern "C" __global__ void wh_eye(void* out, unsigned kind, const unsigned char* keep, unsigned b,
                                  unsigned n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, nn = (u64)n * n;
    if (t >= nn * b) return;
    unsigned item = (unsigned)(t / nn), q = (unsigned)(t % nn), i = q / n, j = q % n;
    bool one = i == j && (!keep || keep[(u64)item * n + j]);
    double v = one ? 1.0 : 0.0;
    if (kind == 0) ((float*)out)[t] = (float)v;
    else if (kind == 1) ((double*)out)[t] = v;
    else if (kind == 2) ((float2*)out)[t] = make_float2((float)v, 0.f);
    else ((double2*)out)[t] = make_double2(v, 0.0);
}

// unit_coil_rss (eps 1e-8 in the real dtype): the coil sum of |m|^2 in groups of 16, as the
// host's rss_eps; one thread per (item, voxel).
__device__ __forceinline__ float wh_mag(float v) { return fabsf(v); }
__device__ __forceinline__ double wh_mag(double v) { return fabs(v); }
__device__ __forceinline__ float wh_mag(float2 v) { return hypot_cr(v.x, v.y); }
__device__ __forceinline__ double wh_mag(double2 v) { return hypot64_cr(v.x, v.y); }
__device__ __forceinline__ float wh_over(float v, float d) { return xn_div(v, d); }
__device__ __forceinline__ double wh_over(double v, double d) { return xn_div(v, d); }
__device__ __forceinline__ float2 wh_over(float2 v, float d) { float r = xn_div(1.f, d); return make_float2(xn_mul(v.x, r), xn_mul(v.y, r)); }
__device__ __forceinline__ double2 wh_over(double2 v, double d) { double r = xn_div(1.0, d); return make_double2(xn_mul(v.x, r), xn_mul(v.y, r)); }
template <typename T, typename R>
__device__ void wh_unit(const T* m, T* out, unsigned coils, u64 post, unsigned b) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= post * b) return;
    u64 v = t % post, item = t / post;
    const T* s = m + item * coils * post + v;
    T* o = out + item * coils * post + v;
    R acc = 0;
    for (unsigned g = 0; g < coils; g += 16) {
        R part = 0;
        for (unsigned c = g; c < min(g + 16, coils); ++c) {
            R a = wh_mag(s[(u64)c * post]);
            part = xn_add(part, xn_mul(a, a));
        }
        acc = g == 0 ? part : xn_add(acc, part);
    }
    R d = xn_sqrt(xn_add(acc, (R)1e-8));
    for (unsigned c = 0; c < coils; ++c) o[(u64)c * post] = wh_over(s[(u64)c * post], d);
}
#define WH_UNIT(TAG, T, R)                                                                      \
    extern "C" __global__ void wh_unit_##TAG(const T* m, T* out, unsigned coils, u64 post,      \
                                             unsigned b) {                                      \
        wh_unit<T, R>(m, out, coils, post, b);                                                  \
    }
WH_UNIT(f4, float, float)
WH_UNIT(f8, double, double)
WH_UNIT(c8, float2, float)
WH_UNIT(c16, double2, double)

// |unit| of complex maps into their real dtype.
extern "C" __global__ void wh_abs_c8(const float2* z, float* out, u64 n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) out[t] = hypot_cr(z[t].x, z[t].y);
}
extern "C" __global__ void wh_abs_c16(const double2* z, double* out, u64 n) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) out[t] = hypot64_cr(z[t].x, z[t].y);
}
