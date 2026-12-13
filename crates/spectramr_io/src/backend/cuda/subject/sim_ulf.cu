// SimulateULFFromQMaps: planes `(B, Z, C, X, Y)` of the maps `(B, C, X, Y, Z)`, shifts folded in.
__device__ __forceinline__ float ulf_lo(float v, float lo) { return v < lo ? lo : v; }
// `Ernst::mxy(rho, t1, t2)` with `e = (r1, r2, sin, cos, -tr, -te)`.
__device__ __forceinline__ float ulf_mxy(float rho, float t1, float t2, const float* e) {
    float a = ulf_lo(__fmul_rn(t1, e[0]), 1e-3f), b = ulf_lo(__fmul_rn(t2, e[1]), 1e-3f);
    float e1 = exp_f32(__fmul_rn(__fdiv_rn(1.0f, a), e[4]));
    float e2 = exp_f32(__fmul_rn(__fdiv_rn(1.0f, b), e[5]));
    float num = __fmul_rn(__fmul_rn(rho, e[2]), __fsub_rn(1.0f, e1));
    float den = ulf_lo(__fsub_rn(1.0f, __fmul_rn(e[3], e1)), 1e-8f);
    return __fmul_rn(__fdiv_rn(num, den), e2);
}
template <typename T>
__device__ void ulf_mxy_body(const T* rho, const T* t1, const T* t2, float2* zb, const float* e,
                             unsigned c, unsigned h, unsigned w, unsigned nz,
                             unsigned long long n) {
    unsigned long long j = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (j >= n) return;
    unsigned q = j % w, r = (j / w) % h;
    unsigned long long pl = j / ((unsigned long long)h * w);
    unsigned cc = pl % c, zz = (pl / c) % nz;
    unsigned long long k = pl / ((unsigned long long)c * nz);
    unsigned rr = (r + h / 2) % h, qq = (q + w / 2) % w;
    unsigned long long s = (((k * c + cc) * h + rr) * w + qq) * nz + zz;
    zb[j] = make_float2(ulf_mxy((float)rho[s], (float)t1[s], (float)t2[s], e), 0.0f);
}
extern "C" __global__ void ulf_mxy_f4(const float* rho, const float* t1, const float* t2,
                                      float2* zb, const float* e, unsigned c, unsigned h,
                                      unsigned w, unsigned nz, unsigned long long n) {
    ulf_mxy_body(rho, t1, t2, zb, e, c, h, w, nz, n);
}
extern "C" __global__ void ulf_mxy_f8(const double* rho, const double* t1, const double* t2,
                                      float2* zb, const float* e, unsigned c, unsigned h,
                                      unsigned w, unsigned nz, unsigned long long n) {
    ulf_mxy_body(rho, t1, t2, zb, e, c, h, w, nz, n);
}
// The forward scale, the thermal normals `(re, im)` of the item (`nzs`, `2 n` per item) and the
// tone sum, each at the centred index of the unshifted bin, in the host's operation order.
extern "C" __global__ void ulf_add(float2* zb, const float* nzs, const float2* wts,
                                   const float2* tone, float s, float sigma, unsigned noise,
                                   unsigned nj, unsigned c, unsigned h, unsigned w, unsigned nz,
                                   unsigned long long n) {
    unsigned long long j = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (j >= n) return;
    unsigned q = j % w, r = (j / w) % h;
    unsigned long long pl = j / ((unsigned long long)h * w), cz = (unsigned long long)c * nz;
    unsigned long long k = pl / cz, p = pl % cz, hw = (unsigned long long)h * w, per = cz * hw;
    unsigned ri = (r + h / 2) % h, qi = (q + w / 2) % w;
    float2 v = zb[j];
    v = make_float2(__fmul_rn(v.x, s), __fmul_rn(v.y, s));
    if (noise) {
        unsigned long long at = k * 2 * per + p * hw + (unsigned long long)ri * w + qi;
        v.x = __fadd_rn(v.x, __fmul_rn(sigma, nzs[at]));
        v.y = __fadd_rn(v.y, __fmul_rn(sigma, nzs[at + per]));
        if (nj) {
            float2 acc = make_float2(0.0f, 0.0f);
            const float2* wr = wts + ((k * cz + p) * h + ri) * nj;
            for (unsigned t = 0; t < nj; ++t) {
                float2 a = wr[t], b = tone[(unsigned long long)t * w + qi];
                acc.x = __fadd_rn(acc.x, __fsub_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)));
                acc.y = __fadd_rn(acc.y, __fadd_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x)));
            }
            float mr = __fsub_rn(__fmul_rn(acc.x, 1.0f), __fmul_rn(acc.y, 0.0f));
            float mi = __fadd_rn(__fmul_rn(acc.x, 0.0f), __fmul_rn(acc.y, 1.0f));
            v.x = __fadd_rn(v.x, __fsub_rn(mr, __fmul_rn(mi, 0.0f)));
            v.y = __fadd_rn(v.y, __fadd_rn(__fmul_rn(mr, 0.0f), mi));
        }
    }
    zb[j] = v;
}
// `|z s|` at the fftshifted bin, back to `(B, C, X, Y, Z)`.
extern "C" __global__ void ulf_out(const float2* zb, float* y, float s, unsigned c, unsigned h,
                                   unsigned w, unsigned nz, unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned dd = i % nz, q = (i / nz) % w, r = (i / ((unsigned long long)nz * w)) % h;
    unsigned long long cw = i / ((unsigned long long)nz * w * h);
    unsigned cc = cw % c;
    unsigned long long k = cw / c;
    unsigned ru = (r + (h + 1) / 2) % h, qu = (q + (w + 1) / 2) % w;
    float2 v = zb[(((k * nz + dd) * c + cc) * h + ru) * w + qu];
    y[i] = rt_canon(hypot_cr(__fmul_rn(v.x, s), __fmul_rn(v.y, s)));
}
// Radix-select keys of each item's positive T1 (others sort past every positive) and the count.
template <typename T>
__device__ void ulf_keys_body(const T* t1, unsigned* keys, unsigned* count, unsigned long long per,
                              unsigned long long n) {
    unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = (float)t1[i];
    bool pos = v > 0.0f;
    keys[i] = pos ? __float_as_uint(v) : 0xffffffffu;
    if (pos) atomicAdd(count + i / per, 1u);
}
extern "C" __global__ void ulf_keys_f4(const float* t1, unsigned* keys, unsigned* count,
                                       unsigned long long per, unsigned long long n) {
    ulf_keys_body(t1, keys, count, per, n);
}
extern "C" __global__ void ulf_keys_f8(const double* t1, unsigned* keys, unsigned* count,
                                       unsigned long long per, unsigned long long n) {
    ulf_keys_body(t1, keys, count, per, n);
}
// Status 1, with the median in aux 0, where an item has a positive T1 whose lower median lies
// outside [lo, hi] ms.
extern "C" __global__ void ulf_units(const unsigned* state, const unsigned* count, int* status,
                                     double* aux, double lo, double hi, unsigned b) {
    unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= b || count[k] == 0) return;
    double m = (double)__uint_as_float(state[5 * k]);
    if (!(m >= lo && m <= hi)) {
        aux[2 * k] = m;
        status[k] = 1;
    }
}
// `b` copies of the 16-double identity affine.
extern "C" __global__ void ulf_eye(const double* e, double* y, unsigned b) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 16 * b) y[i] = e[i % 16];
}
