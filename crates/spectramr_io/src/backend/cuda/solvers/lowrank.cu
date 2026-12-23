// The low-rank lane: a block of the Casorati matrix is (pixels, frames), the image a vector
// (items, frames, h, w). Gram, eigendecomposition (eigh_jacobi, its own module) and projector are
// float64, as the host's. blockIdx.x is `mat * parts + part`, `mat = item * blocks + block`.

#define LR_E 32
// Pixels of a matrix that one block takes: a large matrix is spread over `parts` blocks.
#define LR_CHUNK 1024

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

// Entry (side s, long l) of a block: frame s at pixel l, or with `flip` pixel s at frame l, zero
// past the block's pixels (`at` is then -1).
__device__ __forceinline__ long long lr_at(const LrBlock& k, unsigned flip, unsigned s, unsigned l,
                                           ULL hw) {
    if (!flip) return (long long)(lr_pixel(k, l) + s * hw);
    return s < k.pixels ? (long long)(lr_pixel(k, s) + l * hw) : -1;
}

// G[i][j] = sum_p conj(M[p][i]) M[p][j], i >= j: blockIdx.y is the entry of the lower triangle.
// With `flip` the roles of the `nf` frames and the block's pixels are swapped, `frames` the side.
// With one part `out` is G (frames x frames per matrix), else the parts' sums (mat, part, entry).
extern "C" __global__ void lr_gram(const float2* x, double2* out, unsigned frames, unsigned h,
                                   unsigned w, unsigned bh, unsigned bw, unsigned sh, unsigned sw,
                                   unsigned blocks, unsigned parts, unsigned nf,
                                   unsigned flip) {
    __shared__ double re[64], im[64];
    unsigned mat = blockIdx.x / parts, part = blockIdx.x % parts, item = mat / blocks;
    unsigned entry = blockIdx.y, i = 0, j = entry;
    while (j > i) j -= ++i;
    LrBlock k = lr_block(mat % blocks, h, w, bh, bw, sh, sw);
    ULL hw = (ULL)h * w, base = (ULL)item * nf * hw;
    double a = 0.0, b = 0.0;
    unsigned end = min(flip ? nf : k.pixels, (part + 1) * LR_CHUNK);
    for (unsigned p = part * LR_CHUNK + threadIdx.x; p < end; p += blockDim.x) {
        long long s = lr_at(k, flip, i, p, hw), t = lr_at(k, flip, j, p, hw);
        if (s < 0 || t < 0) continue;
        float2 u = x[base + s], v = x[base + t];
        a += (double)u.x * v.x + (double)u.y * v.y;
        b += (double)u.x * v.y - (double)u.y * v.x;
    }
    double sr = block_fold(a, re, FoldAdd());
    __syncthreads();
    double si = block_fold(b, im, FoldAdd());
    if (threadIdx.x != 0) return;
    ULL tri = (ULL)frames * (frames + 1) / 2;
    ULL to = parts == 1 ? (ULL)mat * frames * frames + i * frames + j
                        : ((ULL)mat * parts + part) * tri + entry;
    out[to] = make_double2(sr, si);
}

// G[i][j] = the parts' sums in part order: one thread per (mat, entry).
extern "C" __global__ void lr_gather(const double2* sums, double2* g, unsigned frames,
                                     unsigned parts) {
    unsigned mat = blockIdx.x, entry = blockIdx.y, i = 0, j = entry;
    while (j > i) j -= ++i;
    ULL tri = (ULL)frames * (frames + 1) / 2;
    double a = 0.0, b = 0.0;
    for (unsigned q = 0; q < parts; q++) {
        double2 s = sums[((ULL)mat * parts + q) * tri + entry];
        a += s.x;
        b += s.y;
    }
    g[(ULL)mat * frames * frames + i * frames + j] = make_double2(a, b);
}

// ||B^H B - I||_F of the (rows, cols) basis, row-major, one item per block.
extern "C" __global__ void lr_ortho(const float2* m, unsigned rows, unsigned cols, double* out) {
    double sum = 0.0;
    for (unsigned i = 0; i < cols; i++)
        for (unsigned j = 0; j < cols; j++) {
            double a = i == j ? -1.0 : 0.0, b = 0.0;
            for (unsigned r = 0; r < rows; r++) {
                float2 u = m[r * cols + i], v = m[r * cols + j];
                a += (double)u.x * v.x + (double)u.y * v.y;
                b += (double)u.x * v.y - (double)u.y * v.x;
            }
            sum += a * a + b * b;
        }
    out[blockIdx.x] = sqrt(sum);
}

// The Marchenko-Pastur rule of solvers/lowrank/mp.rs: sigma and the first signal column.
__device__ __forceinline__ void lr_noise(const double* lam, unsigned e, unsigned pixels,
                                         unsigned frames, double* sigma, unsigned* first) {
    unsigned r = min(pixels, frames);
    double q = (double)max(pixels, frames), low = max(lam[e - r], 0.0) / q;
    double sum = 0.0, sigma2 = 0.0;
    unsigned cut = 0;
    for (unsigned p = 0; p < r; p++) {
        double v = max(lam[e - r + p], 0.0) / q;
        sum += v;
        double mean = sum / (p + 1);
        if ((v - low) / (4.0 * sqrt((p + 1) / q)) <= mean) {
            sigma2 = mean;
            cut = p + 1;
        }
    }
    *sigma = sqrt(sigma2);
    *first = e - r + cut;
}

// M <- M V diag(g) V^H, the projector built once in shared memory: g = max(0, 1 - t / s), or with
// `mp` 1 above the noise edge, when sigma and rank are also added to the block's pixels.
extern "C" __global__ void lr_shrink(float2* x, const double2* v, const double* lam,
                                     const double* t, unsigned frames, unsigned h, unsigned w,
                                     unsigned bh, unsigned bw, unsigned sh, unsigned sw,
                                     unsigned blocks, unsigned parts, unsigned mp,
                                     float2* sigma, float2* rank, unsigned nf, unsigned flip) {
    __shared__ double2 proj[LR_E * LR_E];
    __shared__ double gain[LR_E];
    unsigned mat = blockIdx.x / parts, part = blockIdx.x % parts, item = mat / blocks, e = frames;
    const double2* V = v + (ULL)mat * e * e;
    LrBlock k = lr_block(mat % blocks, h, w, bh, bw, sh, sw);
    double noise = 0.0;
    unsigned first = 0;
    if (mp) lr_noise(lam + (ULL)mat * e, e, k.pixels, nf, &noise, &first);
    for (unsigned j = threadIdx.x; j < e; j += blockDim.x) {
        double l = lam[(ULL)mat * e + j], s = sqrt(l < 0.0 ? 0.0 : l);
        if (mp) {
            gain[j] = l != l ? l : (j >= first ? 1.0 : 0.0);
        } else {
            double c = t[item];
            gain[j] = s != s ? s : (s > c ? (s - c) / s : 0.0);
        }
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
    ULL hw = (ULL)h * w, base = (ULL)item * nf * hw;
    float2 row[LR_E];
    // The noise maps go by pixel, whichever index the loop below runs over.
    if (mp)
        for (unsigned p = part * LR_CHUNK + threadIdx.x; p < min(k.pixels, (part + 1) * LR_CHUNK);
             p += blockDim.x) {
            ULL q = (ULL)item * hw + lr_pixel(k, p);
            sigma[q].x += (float)noise;
            rank[q].x += (float)(e - first);
        }
    unsigned end = min(flip ? nf : k.pixels, (part + 1) * LR_CHUNK);
    for (unsigned p = part * LR_CHUNK + threadIdx.x; p < end; p += blockDim.x) {
        for (unsigned r = 0; r < e; r++) {
            long long s = lr_at(k, flip, r, p, hw);
            row[r] = s < 0 ? make_float2(0.f, 0.f) : x[base + s];
        }
        for (unsigned c = 0; c < e; c++) {
            double a = 0.0, b = 0.0;
            for (unsigned r = 0; r < e; r++) {
                double2 m = proj[r * e + c];
                a += (double)row[r].x * m.x - (double)row[r].y * m.y;
                b += (double)row[r].x * m.y + (double)row[r].y * m.x;
            }
            long long s = lr_at(k, flip, c, p, hw);
            if (s >= 0) x[base + s] = make_float2((float)a, (float)b);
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
    // Up to 2 LR_E columns are held; a longer series is read in place.
    float2 in[2 * LR_E];
    const bool held = cols <= 2 * LR_E;
    const ULL step = held ? 1 : hw;
    SV_ITEMS(it, items) {
        const float2* own = x + (ULL)it * cols * hw + p;
        const float2* from = held ? in : own;
        if (held)
            for (unsigned c = 0; c < cols; c++) in[c] = own[c * hw];
        for (unsigned r = 0; r < rows; r++) {
            float a = 0.f, b = 0.f;
            for (unsigned c = 0; c < cols; c++) {
                float2 k = m[adjoint ? c * rows + r : r * cols + c];
                if (adjoint) k.y = -k.y;
                a += k.x * from[c * step].x - k.y * from[c * step].y;
                b += k.x * from[c * step].y + k.y * from[c * step].x;
            }
            y[((ULL)it * rows + r) * hw + p] = make_float2(a, b);
        }
    }
}
