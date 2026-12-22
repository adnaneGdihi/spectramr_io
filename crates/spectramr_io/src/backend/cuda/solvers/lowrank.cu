// The low-rank lane: a block of the Casorati matrix is (pixels, frames), the image a vector
// (items, frames, h, w). Gram, eigendecomposition (eigh_jacobi, its own module) and projector are
// float64, as the host's. One CUDA block per matrix `item * blocks + block` in blockIdx.x.

#define LR_E 32

struct LrBlock {
    unsigned h, w, bh, bw, sh, sw, rows, cols, top, left, pixels;
};

__device__ __forceinline__ LrBlock lr_block(unsigned b, unsigned h, unsigned w, unsigned bh,
                                            unsigned bw, unsigned sh, unsigned sw) {
    unsigned across = (w + bw - 1) / bw, i = b / across, j = b % across;
    LrBlock k = {h, w, bh, bw, sh, sw, min(bh, h - i * bh), min(bw, w - j * bw), i * bh, j * bw, 0};
    k.pixels = k.rows * k.cols;
    return k;
}

// Offset in its plane of the block's pixel p.
__device__ __forceinline__ ULL lr_pixel(const LrBlock& k, unsigned p) {
    unsigned r = (k.sh + k.top + p / k.cols) % k.h, c = (k.sw + k.left + p % k.cols) % k.w;
    return (ULL)r * k.w + c;
}

// G[i][j] = sum_p conj(M[p][i]) M[p][j], i >= j: blockIdx.y is the entry of the lower triangle.
extern "C" __global__ void lr_gram(const float2* x, double2* g, unsigned frames, unsigned h,
                                   unsigned w, unsigned bh, unsigned bw, unsigned sh, unsigned sw,
                                   unsigned blocks) {
    __shared__ double re[64], im[64];
    unsigned mat = blockIdx.x, item = mat / blocks, i = 0, j = blockIdx.y;
    while (j > i) j -= ++i;
    LrBlock k = lr_block(mat % blocks, h, w, bh, bw, sh, sw);
    ULL hw = (ULL)h * w, base = (ULL)item * frames * hw;
    double a = 0.0, b = 0.0;
    for (unsigned p = threadIdx.x; p < k.pixels; p += blockDim.x) {
        ULL at = base + lr_pixel(k, p);
        float2 u = x[at + i * hw], v = x[at + j * hw];
        a += (double)u.x * v.x + (double)u.y * v.y;
        b += (double)u.x * v.y - (double)u.y * v.x;
    }
    double sr = block_fold(a, re, FoldAdd());
    __syncthreads();
    double si = block_fold(b, im, FoldAdd());
    if (threadIdx.x == 0) g[(ULL)mat * frames * frames + i * frames + j] = make_double2(sr, si);
}

// M <- M V diag(max(0, 1 - t / s)) V^H, the projector built once in shared memory.
extern "C" __global__ void lr_shrink(float2* x, const double2* v, const double* lam,
                                     const double* t, unsigned frames, unsigned h, unsigned w,
                                     unsigned bh, unsigned bw, unsigned sh, unsigned sw,
                                     unsigned blocks) {
    __shared__ double2 proj[LR_E * LR_E];
    __shared__ double gain[LR_E];
    unsigned mat = blockIdx.x, item = mat / blocks, e = frames;
    const double2* V = v + (ULL)mat * e * e;
    for (unsigned j = threadIdx.x; j < e; j += blockDim.x) {
        double l = lam[(ULL)mat * e + j], s = sqrt(l < 0.0 ? 0.0 : l), c = t[item];
        gain[j] = s != s ? s : (s > c ? (s - c) / s : 0.0);
    }
    __syncthreads();
    for (unsigned q = threadIdx.x; q < e * e; q += blockDim.x) {
        unsigned r = q / e, c = q % e;
        double a = 0.0, b = 0.0;
        for (unsigned j = 0; j < e; j++) {
            double2 p = V[r * e + j], o = V[c * e + j];
            double pr = p.x * gain[j], pi = p.y * gain[j];
            a += pr * o.x + pi * o.y;
            b += pi * o.x - pr * o.y;
        }
        proj[q] = make_double2(a, b);
    }
    __syncthreads();
    LrBlock k = lr_block(mat % blocks, h, w, bh, bw, sh, sw);
    ULL hw = (ULL)h * w, base = (ULL)item * frames * hw;
    float2 row[LR_E];
    for (unsigned p = threadIdx.x; p < k.pixels; p += blockDim.x) {
        ULL at = base + lr_pixel(k, p);
        for (unsigned r = 0; r < e; r++) row[r] = x[at + r * hw];
        for (unsigned c = 0; c < e; c++) {
            double a = 0.0, b = 0.0;
            for (unsigned r = 0; r < e; r++) {
                double2 m = proj[r * e + c];
                a += (double)row[r].x * m.x - (double)row[r].y * m.y;
                b += (double)row[r].x * m.y + (double)row[r].y * m.x;
            }
            x[at + c * hw] = make_float2((float)a, (float)b);
        }
    }
}

struct LrSingular {
    const double* w;
    ULL n;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        double l = w[it * n + e];
        return sqrt(l < 0.0 ? 0.0 : l);
    }
};

extern "C" __global__ void lr_sum(const double* w, unsigned long long n, unsigned items,
                                  double* out) {
    sv_reduce(LrSingular{w, n}, FoldAdd(), n, items, out);
}

// y = M x along the frames of each pixel; M is (rows, cols) complex64.
extern "C" __global__ void lr_mix(const float2* m, unsigned rows, unsigned cols,
                                  unsigned adjoint, unsigned long long hw, const float2* x, float2* y,
                                  unsigned items) {
    ULL p = SV_E;
    if (p >= hw) return;
    float2 in[2 * LR_E];
    SV_ITEMS(it, items) {
        for (unsigned c = 0; c < cols; c++) in[c] = x[((ULL)it * cols + c) * hw + p];
        for (unsigned r = 0; r < rows; r++) {
            float a = 0.f, b = 0.f;
            for (unsigned c = 0; c < cols; c++) {
                float2 k = m[adjoint ? c * rows + r : r * cols + c];
                if (adjoint) k.y = -k.y;
                a += k.x * in[c].x - k.y * in[c].y;
                b += k.x * in[c].y + k.y * in[c].x;
            }
            y[((ULL)it * rows + r) * hw + p] = make_float2(a, b);
        }
    }
}
