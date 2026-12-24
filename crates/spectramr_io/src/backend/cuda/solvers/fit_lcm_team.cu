// What a block does as a team for one voxel of `lc_fit`: its workspace, sums over rows, the DFT and
// the dense solves. Everything a branch depends on is the same in every thread.

#define LC_PI 3.14159265358979323846

struct LcJob {
    unsigned n, skip, k, rows, m;
    int first;
    unsigned splines, shifts;
    double smooth, ppm, dt, reach, widest, step, effective, sd[3];
    unsigned max_iter;
    double gtol, xtol, limit;
    unsigned curve;
    __device__ unsigned q() const { return 3 * k + 2 + splines; }
    __device__ unsigned columns() const { return k + splines; }
    // Entries the sums over the rows give at most at once.
    __device__ unsigned entries() const {
        unsigned c = 3 * k + 2;
        return max(m ? c * (c + 1) / 2 : k * (k + 1) / 2, max(3 * columns(), 256u));
    }
};

// One voxel's part of the workspace; `LcmSpace::doubles` in fit_lcm.rs is its length.
struct LcSpace {
    double2 *y, *data, *z, *u, *tu, *fft;
    double *res, *part, *sum, *x, *trial, *d, *free, *var, *g, *gn, *a, *an, *b, *w;
    __device__ LcSpace(const LcJob& j, double* p) {
        unsigned q = j.q(), r = j.rows, e = j.entries();
        auto complex = [&](ULL n) { double2* at = (double2*)p; p += 2 * n; return at; };
        // Some of these hold complex values at times, so all start on a pair.
        auto real = [&](ULL n) { double* at = p; p += n + (n & 1); return at; };
        y = complex(j.n);
        data = complex(r);
        z = complex(r);
        u = complex((ULL)j.k * r);
        tu = complex(j.m ? (ULL)j.k * r : 0);
        fft = complex(2ull * j.m);
        res = real(2ull * r);
        part = real(6ull * e);
        sum = real(6ull * e);
        x = real(q);
        trial = real(q);
        d = real(q);
        free = real(q);
        var = real(q);
        g = real(q);
        gn = real(q);
        a = real((ULL)q * q);
        an = real((ULL)q * q);
        b = real((ULL)q * q);
        w = real((ULL)q * q);
    }
};

__device__ __forceinline__ double2 lc_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ double2 lc_polar(double r, double angle) {
    double s, c;
    sincos(angle, &s, &c);
    return make_double2(r * c, r * s);
}

// Thread 0's value in every thread.
__device__ double lc_share(double v, double* sh) {
    __syncthreads();
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    double got = sh[0];
    __syncthreads();
    return got;
}

// sum[c * M + v] = sum_{i < n} f(c, i)[v] for the `count` entries c. Few entries are cut into parts,
// so that every thread has work.
template <int M, class F>
__device__ void lc_sums(const LcSpace& s, unsigned count, unsigned n, F f) {
    unsigned nt = blockDim.x, parts = max(1u, nt / count);
    __syncthreads();
    for (unsigned e = threadIdx.x; e < count * parts; e += nt) {
        double acc[M] = {}, v[M];
        unsigned c = e / parts;
        for (unsigned i = e % parts; i < n; i += parts) {
            f(c, i, v);
            for (int j = 0; j < M; j++) acc[j] += v[j];
        }
        for (int j = 0; j < M; j++) s.part[(ULL)e * M + j] = acc[j];
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < count * M; e += nt) {
        double acc = 0.0;
        for (unsigned p = 0; p < parts; p++) acc += s.part[((ULL)(e / M) * parts + p) * M + e % M];
        s.sum[e] = acc;
    }
    __syncthreads();
}

// The DFT of `s.fft[0 .. m]` by Stockham's radix-4 passes and a last radix-2 one; returns where it
// is. `tw[j] = exp(-2 pi i j / m)`.
__device__ const double2* lc_dft(const LcSpace& s, unsigned m, const double2* tw) {
    double2 *x = s.fft, *y = s.fft + m;
    unsigned len = m, stride = 1;
    __syncthreads();
    while (len > 1) {
        unsigned radix = len >= 4 ? 4 : 2, part = len / radix, jump = m / radix;
        for (unsigned e = threadIdx.x; e < jump; e += blockDim.x) {
            unsigned p = e / stride, q = e % stride;
            double2 a = x[e], b = x[e + jump];
            double2* o = y + q + stride * radix * p;
            if (radix == 2) {
                o[0] = make_double2(a.x + b.x, a.y + b.y);
                o[stride] = make_double2(a.x - b.x, a.y - b.y);
                continue;
            }
            double2 c = x[e + 2 * jump], d = x[e + 3 * jump];
            double2 ac = make_double2(a.x + c.x, a.y + c.y), am = make_double2(a.x - c.x, a.y - c.y);
            double2 bd = make_double2(b.x + d.x, b.y + d.y);
            double2 jm = make_double2(-(b.y - d.y), b.x - d.x);
            unsigned at = p * stride;
            o[0] = make_double2(ac.x + bd.x, ac.y + bd.y);
            o[stride] = lc_mul(tw[at], make_double2(am.x - jm.x, am.y - jm.y));
            o[2 * stride] = lc_mul(tw[2 * at], make_double2(ac.x - bd.x, ac.y - bd.y));
            o[3 * stride] = lc_mul(tw[3 * at], make_double2(am.x + jm.x, am.y + jm.y));
        }
        __syncthreads();
        double2* t = x;
        x = y;
        y = t;
        len = part;
        stride *= radix;
    }
    return x;
}

// `out[i]` = the window's bins of the DFT of wave(sample).
template <class F>
__device__ void lc_window(const LcJob& j, const LcSpace& s, const double2* tw, F wave,
                          double2* out) {
    __syncthreads();
    for (unsigned i = threadIdx.x; i < j.m; i += blockDim.x)
        s.fft[i] = i < j.n ? wave(i) : make_double2(0.0, 0.0);
    const double2* bins = lc_dft(s, j.m, tw);
    double scale = sqrt(2.0 / j.m);
    for (unsigned i = threadIdx.x; i < j.rows; i += blockDim.x) {
        // m is a power of two: the mask is the remainder, of a negative bin too.
        double2 v = bins[(unsigned)(j.first + (int)i) & (j.m - 1)];
        out[i] = make_double2(v.x * scale, v.y * scale);
    }
    __syncthreads();
}

#define LC_PIVOT 1e-12
// b <- L of the equilibrated `a` with (1 + lam) on its diagonal; what is not free leaves it.
__device__ bool lc_factor(const LcSpace& s, const double* a, unsigned q, double lam, double* sh) {
    unsigned tid = threadIdx.x, nt = blockDim.x;
    double bad = 0.0;
    __syncthreads();
    for (unsigned j = tid; j < q; j += nt) {
        double v = s.free[j] ? 1.0 / sqrt(a[(ULL)j * q + j] * (1.0 + lam)) : 0.0;
        if (!isfinite(v)) bad = 1.0;
        s.d[j] = v;
    }
    bad = block_fold(bad, sh, SvMax());
    __syncthreads();
    if (bad > 0.0) return false;
    for (unsigned e = tid; e < q * q; e += nt) {
        unsigned r = e / q, c = e % q;
        if (c < r) s.b[e] = a[e] * (s.d[r] * s.d[c]);
        if (c == r) s.b[e] = 1.0;
    }
    __syncthreads();
    for (unsigned j = 0; j < q; j++) {
        double v = s.b[(ULL)j * q + j];
        __syncthreads();
        if (!(v > LC_PIVOT)) return false;
        double root = sqrt(v);
        for (unsigned r = j + tid; r < q; r += nt) {
            double* at = s.b + (ULL)r * q + j;
            *at = r == j ? root : *at / root;
        }
        __syncthreads();
        unsigned side = q - j - 1;
        for (unsigned e = tid; e < side * side; e += nt) {
            unsigned r = j + 1 + e / side, c = j + 1 + e % side;
            if (c <= r) s.b[(ULL)r * q + c] -= s.b[(ULL)r * q + j] * s.b[(ULL)c * q + j];
        }
        __syncthreads();
    }
    return true;
}

// v <- D L^-H L^-1 D v.
__device__ void lc_solve(const LcSpace& s, unsigned q, double* v) {
    unsigned tid = threadIdx.x, nt = blockDim.x;
    __syncthreads();
    for (unsigned j = tid; j < q; j += nt) v[j] *= s.d[j];
    __syncthreads();
    for (unsigned j = 0; j < q; j++) {
        if (tid == 0) v[j] /= s.b[(ULL)j * q + j];
        __syncthreads();
        for (unsigned r = j + 1 + tid; r < q; r += nt) v[r] -= s.b[(ULL)r * q + j] * v[j];
        __syncthreads();
    }
    for (unsigned j = q; j-- > 0;) {
        if (tid == 0) v[j] /= s.b[(ULL)j * q + j];
        __syncthreads();
        for (unsigned r = tid; r < j; r += nt) v[r] -= s.b[(ULL)j * q + r] * v[j];
        __syncthreads();
    }
    for (unsigned j = tid; j < q; j += nt) v[j] *= s.d[j];
    __syncthreads();
}

// The diagonal of the inverse: a thread solves for a column of L^-1.
__device__ void lc_variances(const LcSpace& s, unsigned q) {
    __syncthreads();
    for (unsigned c = threadIdx.x; c < q; c += blockDim.x) {
        double size = 0.0;
        for (unsigned i = c; i < q; i++) {
            const double* row = s.b + (ULL)i * q;
            double v = i == c ? 1.0 : 0.0;
            for (unsigned l = c; l < i; l++) v -= row[l] * s.w[(ULL)l * q + c];
            v /= row[i];
            s.w[(ULL)i * q + c] = v;
            size += v * v;
        }
        s.var[c] = size * s.d[c] * s.d[c];
    }
    __syncthreads();
}
