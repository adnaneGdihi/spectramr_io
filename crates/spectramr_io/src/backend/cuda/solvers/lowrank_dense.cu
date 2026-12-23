// Dense complex128 helpers of the structured low-rank methods; matrices are row-major and
// contiguous, one per item. The products are cuBLAS.

// theta, u = the last k eigenvalues and columns of w, v, for the flagged items.
extern "C" __global__ void ds_take_top(const double* w, const double2* v, const double* flags,
                                       unsigned rows, unsigned cols, unsigned k, double* theta,
                                       double2* u) {
    unsigned it = blockIdx.y;
    if (flags[it] == 0.0) return;
    ULL e = SV_E;
    if (e >= (ULL)rows * k) return;
    unsigned r = (unsigned)(e / k), c = (unsigned)(e % k);
    u[(ULL)it * rows * k + e] = v[((ULL)it * rows + r) * cols + cols - k + c];
    if (r == 0) theta[(ULL)it * k + c] = w[(ULL)it * cols + cols - k + c];
}

extern "C" __global__ void ds_scale(double alpha, const double2* a, const double* d, double beta,
                                    unsigned long long size, unsigned cols, unsigned len,
                                    unsigned items, double2* out) {
    ULL e = SV_E;
    if (e >= size) return;
    SV_ITEMS(it, items) {
        double s = d ? alpha * d[(ULL)it * len + e % cols] : alpha;
        double2 v = a[(ULL)it * size + e];
        double2 o = beta == 0.0 ? make_double2(0.0, 0.0) : out[(ULL)it * size + e];
        out[(ULL)it * size + e] = make_double2(beta * o.x + s * v.x, beta * o.y + s * v.y);
    }
}

#define DS_MAX_K 2048
// Cholesky of D G D in place (lower triangle), then y <- y D L^-H, one item per block.
extern "C" __global__ void ds_orth(double2* gram, double2* y, unsigned rows, unsigned k) {
    __shared__ double d[DS_MAX_K];
    __shared__ double pivot;
    unsigned tid = threadIdx.x, nt = blockDim.x;
    double2* g = gram + (ULL)blockIdx.x * k * k;
    for (unsigned j = tid; j < k; j += nt) {
        double v = g[(ULL)j * k + j].x;
        d[j] = v == 0.0 ? 0.0 : 1.0 / sqrt(v);
    }
    __syncthreads();
    for (ULL x = tid; x < (ULL)k * k; x += nt) {
        double s = d[x / k] * d[x % k];
        g[x].x *= s;
        g[x].y *= s;
    }
    __syncthreads();
    for (unsigned j = 0; j < k; j++) {
        if (tid == 0) {
            // As on the host: a dependent column becomes 0, NaN spreads.
            double v = g[(ULL)j * k + j].x;
            pivot = v <= 1e-13 ? (double)INFINITY : sqrt(v);
            g[(ULL)j * k + j] = make_double2(pivot, 0.0);
        }
        __syncthreads();
        for (unsigned r = j + 1 + tid; r < k; r += nt) {
            g[(ULL)r * k + j].x /= pivot;
            g[(ULL)r * k + j].y /= pivot;
        }
        __syncthreads();
        ULL side = k - j - 1;
        for (ULL x = tid; x < side * side; x += nt) {
            unsigned r = j + 1 + (unsigned)(x / side), c = j + 1 + (unsigned)(x % side);
            if (c > r) continue;
            double2 a = g[(ULL)r * k + j], b = g[(ULL)c * k + j];
            g[(ULL)r * k + c].x -= a.x * b.x + a.y * b.y;
            g[(ULL)r * k + c].y -= a.y * b.x - a.x * b.y;
        }
        __syncthreads();
    }
    for (unsigned p = tid; p < rows; p += nt) {
        double2* row = y + ((ULL)blockIdx.x * rows + p) * k;
        for (unsigned j = 0; j < k; j++) {
            double a = row[j].x * d[j], b = row[j].y * d[j];
            for (unsigned c = 0; c < j; c++) {
                double2 l = g[(ULL)j * k + c], v = row[c];
                a -= v.x * l.x + v.y * l.y;
                b -= v.y * l.x - v.x * l.y;
            }
            double inv = 1.0 / g[(ULL)j * k + j].x;
            row[j] = make_double2(a * inv, b * inv);
        }
    }
}

extern "C" __global__ void ds_entry(const double* d, unsigned len, unsigned j, double* out,
                                    unsigned items) {
    ULL it = SV_E;
    if (it < items) out[it] = d[it * len + j];
}

// rank > 0 keeps the last rank columns; else those with theta > cut^2 theta[len - 1].
extern "C" __global__ void ds_gains(const double* theta, unsigned len, unsigned rank, double cut,
                                    double* g, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)len * items) return;
    unsigned j = (unsigned)(e % len);
    bool kept = rank > 0 ? j + rank >= len : theta[e] > cut * cut * theta[e - j + len - 1];
    g[e] = kept ? 1.0 : 0.0;
}

extern "C" __global__ void ds_tail(const double2* a, const double* theta, const double* g,
                                   unsigned n, unsigned len, double* out) {
    unsigned it = blockIdx.x;
    if (threadIdx.x != 0) return;
    double trace = 0.0, kept = 0.0;
    for (unsigned j = 0; j < n; j++) trace += a[((ULL)it * n + j) * n + j].x;
    for (unsigned j = 0; j < len; j++) kept += theta[(ULL)it * len + j] * g[(ULL)it * len + j];
    out[it] = trace > 0.0 ? 1.0 - kept / trace : 0.0;
}

struct DsSquare {
    const double2* a;
    ULL n;
    unsigned cols, from;
    __device__ __forceinline__ double operator()(unsigned it, ULL e) const {
        if (e % cols < from) return 0.0;
        double2 v = a[it * n + e];
        return v.x * v.x + v.y * v.y;
    }
};

extern "C" __global__ void ds_square(const double2* a, unsigned long long n, unsigned cols,
                                     unsigned from, unsigned items, double* out) {
    sv_reduce(DsSquare{a, n, cols, from}, FoldAdd(), n, items, out);
}

// The Hankel matrix (rows: window positions, cols: (coil, a, b)) of one item's k-space.
extern "C" __global__ void ds_lift(const float2* x, unsigned h, unsigned w, unsigned kh,
                                   unsigned kw, unsigned coils, double2* lifted) {
    unsigned across = w - kw + 1, cols = coils * kh * kw;
    ULL e = SV_E, size = (ULL)(h - kh + 1) * across * cols;
    if (e >= size) return;
    ULL p = e / cols;
    unsigned col = (unsigned)(e % cols), c = col / (kh * kw);
    unsigned a = col / kw % kh, b = col % kw;
    float2 v = x[((ULL)c * h + p / across + a) * w + p % across + b];
    lifted[e] = make_double2(v.x, v.y);
}

// Each sample is the mean of the entries that hold it.
extern "C" __global__ void ds_unlift(const double2* lifted, unsigned h, unsigned w, unsigned kh,
                                     unsigned kw, unsigned coils, float2* x) {
    unsigned down = h - kh + 1, across = w - kw + 1, cols = coils * kh * kw;
    ULL e = SV_E;
    if (e >= (ULL)coils * h * w) return;
    unsigned c = (unsigned)(e / ((ULL)h * w)), r = (unsigned)(e / w % h), q = (unsigned)(e % w);
    double re = 0.0, im = 0.0;
    unsigned count = 0;
    for (unsigned a = 0; a < kh && a <= r; a++) {
        for (unsigned b = 0; b < kw && b <= q; b++) {
            unsigned top = r - a, left = q - b;
            if (top >= down || left >= across) continue;
            double2 v = lifted[((ULL)top * across + left) * cols + (c * kh + a) * kw + b];
            re += v.x;
            im += v.y;
            count++;
        }
    }
    x[e] = make_float2((float)(re / count), (float)(im / count));
}
