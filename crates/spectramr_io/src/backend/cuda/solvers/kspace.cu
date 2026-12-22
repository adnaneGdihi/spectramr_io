// The calibrated k-space lane (`solvers/kspace`): the Gram matrix of the calibration windows, one
// Cholesky ridge solve per block, the interpolation and the image-space kernels.

// gram[i, j] = sum_r conj(v_r[i]) v_r[j] in window order, the upper triangle mirrored.
extern "C" __global__ void kc_gram(const float2* y, double2* gram, unsigned coils, unsigned ww,
                                   unsigned u, unsigned long long hw, unsigned w, unsigned top,
                                   unsigned left, unsigned across, unsigned rows, unsigned first,
                                   unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)u * u) return;
    unsigned i = (unsigned)(e / u), j = (unsigned)(e % u);
    if (j > i) return;
    ULL from_i = (ULL)(i % coils) * hw + (ULL)(i / coils / ww) * w + i / coils % ww;
    ULL from_j = (ULL)(j % coils) * hw + (ULL)(j / coils / ww) * w + j / coils % ww;
    SV_ITEMS(it, items) {
        const float2* data = y + (first + it) * (ULL)coils * hw;
        double re = 0.0, im = 0.0;
        for (unsigned r = 0; r < rows; ++r) {
            ULL origin = (ULL)(top + r / across) * w + left + r % across;
            float2 a = data[from_i + origin], b = data[from_j + origin];
            double ar = a.x, ai = a.y, br = b.x, bi = b.y;
            re += ar * br + ai * bi;
            im += ar * bi - ai * br;
        }
        double2* g = gram + (first + it) * (ULL)u * u;
        g[(ULL)i * u + j] = make_double2(re, i == j ? 0.0 : im);
        if (i != j) g[(ULL)j * u + i] = make_double2(re, -im);
    }
}

__device__ __forceinline__ double2 kc_sub_mul(double2 z, double2 a, double2 b) {  // z - a b
    return make_double2(z.x - (a.x * b.x - a.y * b.y), z.y - (a.x * b.y + a.y * b.x));
}

// One block per matrix: (G[P, P] + lam ||.||_F / n I) W = G[P, T] by Cholesky; NaN weights when it
// is not positive definite. Matrix q is system q % systems of item first + q / systems.
extern "C" __global__ void kc_ridge(const double2* gram, const unsigned* start,
                                    const unsigned* sources, const unsigned* targets, unsigned u,
                                    unsigned nt, unsigned nmax, double lam, float2* weights,
                                    unsigned long long per, unsigned first, unsigned systems,
                                    unsigned done, double2* scratch) {
    __shared__ double sh[256];
    unsigned q = done + blockIdx.x, item = first + q / systems, s = q % systems;
    unsigned n = start[s + 1] - start[s], t = threadIdx.x, step = blockDim.x;
    const unsigned* src = sources + start[s];
    const double2* g = gram + item * (ULL)u * u;
    double2* a = scratch + blockIdx.x * (ULL)nmax * (nmax + nt);
    double2* b = a + (ULL)nmax * nmax;
    double square = 0.0;
    for (ULL e = t; e < (ULL)n * n; e += step) {
        double2 v = g[(ULL)src[e / n] * u + src[e % n]];
        a[e] = v;
        square += v.x * v.x + v.y * v.y;
    }
    for (ULL e = t; e < (ULL)n * nt; e += step)
        b[e] = g[(ULL)src[e / nt] * u + targets[s * nt + e % nt]];
    double load = lam * sqrt(block_fold(square, sh, FoldAdd())) / n;
    __syncthreads();
    for (unsigned i = t; i < n; i += step) a[(ULL)i * n + i].x += load;
    bool failed = false;
    for (unsigned k = 0; k < n; ++k) {
        __syncthreads();
        double d = a[(ULL)k * n + k].x;
        failed |= !(d > 0.0);
        double r = sqrt(d);
        __syncthreads();
        if (t == 0) a[(ULL)k * n + k] = make_double2(r, 0.0);
        for (unsigned i = k + 1 + t; i < n; i += step) {
            a[(ULL)i * n + k].x /= r;
            a[(ULL)i * n + k].y /= r;
        }
        __syncthreads();
        for (unsigned i = k + 1 + t; i < n; i += step) {
            double2 lik = a[(ULL)i * n + k];
            for (unsigned j = k + 1; j <= i; ++j) {
                double2 ljk = a[(ULL)j * n + k];
                ljk.y = -ljk.y;
                a[(ULL)i * n + j] = kc_sub_mul(a[(ULL)i * n + j], lik, ljk);
            }
        }
    }
    // L z = b, then L^H x = z.
    for (unsigned back = 0; back < 2; ++back) {
        for (unsigned step_k = 0; step_k < n; ++step_k) {
            unsigned k = back ? n - 1 - step_k : step_k;
            __syncthreads();
            double d = a[(ULL)k * n + k].x;
            for (unsigned c = t; c < nt; c += step) {
                b[(ULL)k * nt + c].x /= d;
                b[(ULL)k * nt + c].y /= d;
            }
            __syncthreads();
            unsigned rest = n - 1 - step_k;
            for (ULL e = t; e < (ULL)rest * nt; e += step) {
                unsigned i = back ? (unsigned)(e / nt) : k + 1 + (unsigned)(e / nt), c = e % nt;
                double2 l = back ? a[(ULL)k * n + i] : a[(ULL)i * n + k];
                if (back) l.y = -l.y;
                b[(ULL)i * nt + c] = kc_sub_mul(b[(ULL)i * nt + c], l, b[(ULL)k * nt + c]);
            }
        }
    }
    float2* w = weights + item * per + (ULL)start[s] * nt;
    float nan = __int_as_float(0x7fc00000);
    for (ULL e = t; e < (ULL)n * nt; e += step)
        w[e] = failed ? make_float2(nan, nan) : make_float2((float)b[e].x, (float)b[e].y);
}

// out[target, point] = sum_k y[source_k, point + offset_k] W[k, target].
extern "C" __global__ void kc_interp(const float2* y, const float2* weights,
                                     unsigned long long per, const unsigned* offsets,
                                     unsigned taps, const unsigned* points, unsigned count,
                                     unsigned coils, unsigned long long hw, float2* out,
                                     unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)count * coils) return;
    unsigned p = points[e / coils], target = e % coils;
    SV_ITEMS(it, items) {
        ULL item = first + it;
        const float2* data = y + item * coils * hw;
        const float2* w = weights + item * per;
        float2 sum = make_float2(0.f, 0.f);
        for (unsigned k = 0; k < taps * coils; ++k) {
            float2 v = data[(k % coils) * hw + (p + offsets[k / coils])];
            float2 c = w[(ULL)k * coils + target];
            sum.x += v.x * c.x - v.y * c.y;
            sum.y += v.x * c.y + v.y * c.x;
        }
        out[item * coils * hw + target * hw + p] = sum;
    }
}

// kernels[source][target][position] = W_target[tap, source]; -1 at the centre of the diagonal.
extern "C" __global__ void kc_scatter(const float2* weights, unsigned long long per,
                                      const unsigned* start, const unsigned* sources,
                                      unsigned total, unsigned coils, unsigned long long hw,
                                      unsigned centre, const unsigned* positions, float2* kernels,
                                      unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)total + coils) return;
    SV_ITEMS(it, items) {
        ULL item = first + it;
        float2* k = kernels + item * coils * coils * hw;
        if (e >= total) {
            unsigned c = (unsigned)(e - total);
            k[(ULL)(c * coils + c) * hw + centre] = make_float2(-1.f, 0.f);
        } else {
            unsigned target = 0;
            while (start[target + 1] <= e) ++target;
            unsigned column = sources[e], tap = column / coils, source = column % coils;
            k[(ULL)(source * coils + target) * hw + positions[tap]] = weights[item * per + e];
        }
    }
}
