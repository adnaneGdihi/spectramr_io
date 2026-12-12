// SVDCoilCompressionOnInput: kernels/linalg/gram.rs (each leaf of 2048 columns summed in four
// interleaved float64 lanes, the leaves added in order), the basis of each slice by Eigh::run
// and fix_phase (coils/compress.rs), and y = B^H x summed in coil order (linalg/mix.rs). Data
// are read in place from the batch layout (B, C, H, W, S); complex elements, or interleaved
// (Re, Im) channel planes (`pairs`).
#define CC_LEAF 2048

template <typename T>
__device__ __forceinline__ double2 cc_at(const T* x, bool pairs, u64 item, unsigned c, unsigned ch,
                                         u64 hw, unsigned S, unsigned s, u64 q) {
    if (pairs) {
        u64 r = ((item * c + ch) * 2) * hw + q, i = r + hw;
        return make_double2((double)x[r * S + s], (double)x[i * S + s]);
    }
    u64 e = ((item * c + ch) * hw + q) * S + s;
    return make_double2((double)x[2 * e], (double)x[2 * e + 1]);
}

// One thread per (item, slice, pair, leaf): the leaf's packed lower-triangle entry.
template <typename T>
__device__ void cc_leaf(const T* x, bool pairs, unsigned b, unsigned c, u64 hw, unsigned S,
                        u64 start, u64 width, unsigned leaves, double2* buf) {
    unsigned pairs_n = c * (c + 1) / 2;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * S * pairs_n * leaves) return;
    unsigned leaf = (unsigned)(t % leaves), pr = (unsigned)((t / leaves) % pairs_n);
    u64 ms = t / leaves / pairs_n;
    unsigned s = (unsigned)(ms % S);
    u64 item = ms / S;
    unsigned i = 0;
    while ((i + 1) * (i + 2) / 2 <= pr) ++i;
    unsigned j = pr - i * (i + 1) / 2;
    u64 a = start + (u64)leaf * CC_LEAF, end = min(a + CC_LEAF, start + width);
    double re[4] = {0.0, 0.0, 0.0, 0.0}, im[4] = {0.0, 0.0, 0.0, 0.0};
    for (u64 q = a; q < end; ++q) {
        int l = (int)((q - a) % 4);
        double2 u = cc_at(x, pairs, item, c, i, hw, S, s, q), v = cc_at(x, pairs, item, c, j, hw, S, s, q);
        re[l] += u.x * v.x + u.y * v.y;
        im[l] += u.y * v.x - u.x * v.y;
    }
    buf[((ms * leaves) + leaf) * pairs_n + pr] = make_double2((re[0] + re[1]) + (re[2] + re[3]),
                                                            (im[0] + im[1]) + (im[2] + im[3]));
}
extern "C" __global__ void cc_leaf_f4(const float* x, unsigned pairs, unsigned b, unsigned c, u64 hw,
                                      unsigned S, u64 start, u64 width, unsigned leaves, double2* buf) {
    cc_leaf<float>(x, pairs != 0, b, c, hw, S, start, width, leaves, buf);
}
extern "C" __global__ void cc_leaf_f8(const double* x, unsigned pairs, unsigned b, unsigned c, u64 hw,
                                      unsigned S, u64 start, u64 width, unsigned leaves, double2* buf) {
    cc_leaf<double>(x, pairs != 0, b, c, hw, S, start, width, leaves, buf);
}

// One thread per (matrix, pair): the leaves in order, over `count`, both triangles.
extern "C" __global__ void cc_gram(const double2* buf, double2* g, u64 mats, unsigned c,
                                   unsigned leaves, double count) {
    unsigned pairs_n = c * (c + 1) / 2;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mats * pairs_n) return;
    unsigned pr = (unsigned)(t % pairs_n);
    u64 ms = t / pairs_n;
    unsigned i = 0;
    while ((i + 1) * (i + 2) / 2 <= pr) ++i;
    unsigned j = pr - i * (i + 1) / 2;
    double2 acc = cz();
    for (unsigned l = 0; l < leaves; ++l) acc = cadd(acc, buf[(ms * leaves + l) * pairs_n + pr]);
    double2 v = cdivr(acc, count);
    double2* m = g + ms * c * c;
    m[i * c + j] = v;
    m[j * c + i] = cconj(v);
}

// One thread per (item, slice): Eigh::run, fix_phase of each kept column, and the mixing
// matrix M[kk][ch] = conj(basis[ch][kk]) rounded to the data precision (`single`).
extern "C" __global__ void cc_basis(const double2* g, u64 mats, unsigned c, unsigned k,
                                    unsigned svd, unsigned single, unsigned S, double2* scratch,
                                    double2* mix, int* status) {
    u64 ms = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (ms >= mats) return;
    u64 nn = (u64)c * c;
    double2* s = scratch + ms * (2 * nn + 3 * c);
    double2 *bm = s, *v = s + nn, *u = s + 2 * nn, *p = u + c;
    double* w = (double*)(p + c);
    double* e = w + c;
    Eg eg = {bm, u, p, 0, e, 0, 1, (int)c};
    int bad = eg_run(eg, g + ms * nn, 1, w, v);
    if (bad) { atomicMax(&status[ms / S], 3 + bad); return; }
    for (unsigned j = 0; j < k; ++j) {
        unsigned col = svd ? c - 1 - j : c - k + j;
        eg_fix_phase(v, (int)c, (int)col, 1e-12, 1);
        for (unsigned row = 0; row < c; ++row) {
            double2 z = v[row * c + col];
            double re = single ? (double)__double2float_rn(z.x) : z.x;
            double im = single ? (double)__double2float_rn(z.y) : z.y;
            mix[(ms * k + j) * c + row] = make_double2(re, 0.0 - im);
        }
    }
}

// y[item, kk, hw, s] = sum_ch M[item, s, kk, ch] x[item, ch, hw, s]; one thread per output.
template <typename R>
__device__ void cc_mix(const R* x, R* y, const double2* mix, bool pairs, unsigned b, unsigned c,
                       unsigned k, u64 hw, unsigned S) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * k * hw * S) return;
    unsigned s = (unsigned)(t % S);
    u64 q = (t / S) % hw, r = t / S / hw;
    unsigned kk = (unsigned)(r % k);
    u64 item = r / k;
    const double2* m = mix + ((item * S + s) * k + kk) * c;
    R re = 0, im = 0;
    for (unsigned ch = 0; ch < c; ++ch) {
        R zr = (R)m[ch].x, zi = (R)m[ch].y, xr, xi;
        if (pairs) {
            u64 pr = ((item * c + ch) * 2) * hw + q;
            xr = x[pr * S + s];
            xi = x[(pr + hw) * S + s];
        } else {
            u64 e = ((item * c + ch) * hw + q) * S + s;
            xr = x[2 * e];
            xi = x[2 * e + 1];
        }
        re = xn_add(re, xn_sub(xn_mul(zr, xr), xn_mul(zi, xi)));
        im = xn_add(im, xn_add(xn_mul(zr, xi), xn_mul(zi, xr)));
    }
    if (pairs) {
        u64 pr = ((item * k + kk) * 2) * hw + q;
        y[pr * S + s] = re;
        y[(pr + hw) * S + s] = im;
    } else {
        u64 e = ((item * k + kk) * hw + q) * S + s;
        y[2 * e] = re;
        y[2 * e + 1] = im;
    }
}
extern "C" __global__ void cc_mix_f4(const float* x, float* y, const double2* mix, unsigned pairs,
                                     unsigned b, unsigned c, unsigned k, u64 hw, unsigned S) {
    cc_mix<float>(x, y, mix, pairs != 0, b, c, k, hw, S);
}
extern "C" __global__ void cc_mix_f8(const double* x, double* y, const double2* mix, unsigned pairs,
                                     unsigned b, unsigned c, unsigned k, u64 hw, unsigned S) {
    cc_mix<double>(x, y, mix, pairs != 0, b, c, k, hw, S);
}
