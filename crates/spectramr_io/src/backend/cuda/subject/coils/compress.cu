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

// Four threads per (item, slice, pair, leaf), one per interleaved lane: lane l sums the leaf's
// columns q = l (mod 4) in order from +0, as the host's lane does, and lane 0 adds the four lane
// sums in the host's pairing. The four lanes are consecutive threads of one warp.
template <typename T>
__device__ void cc_leaf(const T* x, bool pairs, unsigned b, unsigned c, u64 hw, unsigned S,
                        u64 start, u64 width, unsigned leaves, double2* buf) {
    unsigned pairs_n = c * (c + 1) / 2;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * S * pairs_n * leaves * 4) return;
    unsigned lane = (unsigned)(t % 4);
    u64 g = t / 4;
    unsigned leaf = (unsigned)(g % leaves), pr = (unsigned)((g / leaves) % pairs_n);
    u64 ms = g / leaves / pairs_n;
    unsigned s = (unsigned)(ms % S);
    u64 item = ms / S;
    unsigned i = 0;
    while ((i + 1) * (i + 2) / 2 <= pr) ++i;
    unsigned j = pr - i * (i + 1) / 2;
    u64 a = start + (u64)leaf * CC_LEAF, end = min(a + CC_LEAF, start + width);
    double re = 0.0, im = 0.0;
#pragma unroll 4
    for (u64 q = a + lane; q < end; q += 4) {
        double2 u = cc_at(x, pairs, item, c, i, hw, S, s, q), v = cc_at(x, pairs, item, c, j, hw, S, s, q);
        re += u.x * v.x + u.y * v.y;
        im += u.y * v.x - u.x * v.y;
    }
    unsigned w = threadIdx.x & 31, mask = 0xFu << (w & ~3u);
    double r1 = __shfl_down_sync(mask, re, 1, 4), r2 = __shfl_down_sync(mask, re, 2, 4);
    double r3 = __shfl_down_sync(mask, re, 3, 4), i1 = __shfl_down_sync(mask, im, 1, 4);
    double i2 = __shfl_down_sync(mask, im, 2, 4), i3 = __shfl_down_sync(mask, im, 3, 4);
    if (lane == 0)
        buf[((ms * leaves) + leaf) * pairs_n + pr] = make_double2((re + r1) + (r2 + r3), (im + i1) + (i2 + i3));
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

// One block of CC_BT threads per (item, slice): Eigh::run and fix_phase of each kept column
// (eigh_blk.cu, the bits of eg_run), and the mixing matrix M[kk][ch] = conj(basis[ch][kk])
// rounded to the data precision (`single`). Up to CC_SN coils the matrix lives in shared memory;
// above, in the mat's `scratch` (cc_words(c) complex).
#define CC_BT 32
#define CC_SN 32
__device__ __forceinline__ u64 cc_words(unsigned c) { return 2 * (u64)c * c + 7 * (u64)c + 8; }

extern "C" __global__ void __launch_bounds__(CC_BT)
cc_basis(const double2* g, u64 mats, unsigned c, unsigned k, unsigned svd, unsigned single,
         unsigned S, double2* scratch, double2* mix, int* status) {
    __shared__ double2 sz[2 * CC_SN * CC_SN + 3 * CC_SN + 4 * CC_SN + 8];
    __shared__ int flag;
    u64 ms = blockIdx.x, nn = (u64)c * c;
    int n = (int)c, tid = threadIdx.x, nt = blockDim.x;
    double2* z = n <= CC_SN ? sz : scratch + ms * cc_words(c);
    double* r = (double*)(z + 2 * nn + 3 * c);
    Eb eb = {z, z + nn, z + 2 * nn, z + 2 * nn + c, z + 2 * nn + 2 * c,
             r, r + c, r + 2 * c, r + 3 * c, r + 4 * c, r + 5 * c,
             (int*)(r + 5 * c + 8), (int*)(r + 5 * c + 8) + 4, n, tid, nt};
    // eg_load and the identity v, an element each.
    if (tid == 0) flag = 0;
    __syncthreads();
    const double2* a = g + ms * nn;
    for (u64 x = tid; x < nn; x += nt) {
        int i = (int)(x / c), j = (int)(x % c);
        eb.v[x] = i == j ? cone() : cz();
        if (j > i) continue;
        double2 y = a[x];
        if (!cfinite(y)) { flag = 1; continue; }
        if (i == j) {
            eb.b[x] = make_double2(y.x, 0.0);
        } else {
            eb.b[x] = y;
            eb.b[(u64)j * c + i] = cconj(y);
        }
    }
    __syncthreads();
    int bad = flag ? EG_NONFINITE : eb_run(eb);
    if (bad) {
        if (tid == 0) atomicMax(&status[ms / S], 3 + bad);
        return;
    }
    int col0 = svd ? n - 1 : n - (int)k, dir = svd ? -1 : 1;
    eb_fix_phase(eb, (int)k, col0, dir, 1e-12, (double*)eb.b);
    for (u64 x = tid; x < (u64)k * c; x += nt) {
        unsigned j = (unsigned)(x / c), row = (unsigned)(x % c);
        double2 v = eb.v[(u64)row * c + col0 + dir * (int)j];
        if (eb.sw[j]) v = cmul(v, eb.ph[j]);
        double re = single ? (double)__double2float_rn(v.x) : v.x;
        double im = single ? (double)__double2float_rn(v.y) : v.y;
        mix[(ms * k + j) * c + row] = make_double2(re, 0.0 - im);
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
        re = re + (zr * xr - zi * xi);
        im = im + (zr * xi + zi * xr);
    }
    if (pairs) {
        u64 pr = ((item * k + kk) * 2) * hw + q;
        y[pr * S + s] = rt_canon(re);
        y[(pr + hw) * S + s] = rt_canon(im);
    } else {
        u64 e = ((item * k + kk) * hw + q) * S + s;
        y[2 * e] = rt_canon(re);
        y[2 * e + 1] = rt_canon(im);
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
