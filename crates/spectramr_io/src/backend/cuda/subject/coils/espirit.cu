// ESPIRiTSensitivityTransform (coils/espirit.rs, default Rust backend) per (item, slice) "mat":
// the calibration Gram straight from the ACS patches (gram.rs leaves), the leading subspace
// (eigh_top.rs top_subspace) with the Householder reduction spread over one block (every element
// keeps the host's summation order), the projector and the kernel correlation, then per row and
// pixel the twiddled C x C matrix and its top eigenpair (Eigh::run for C <= 4, else Eigh::top).
#define EC_FULL_MAX 4
// Calibration sizes n = k^2 C whose inverse-iteration state fits in static shared memory.
#define EC_SHARED_N 896
// ec_calib's block: the projections and the element updates are spread over it.
#define EC_CALIB_THREADS 512

// One thread per (mat, pair, leaf) of the u = k^2 C calibration rows.
extern "C" __global__ void ec_leaf(const void* x, unsigned kind, unsigned b, unsigned c,
                                   unsigned H, unsigned W, unsigned D, unsigned r0, unsigned c0,
                                   unsigned k, unsigned cols, u64 patches, unsigned leaves,
                                   double2* buf) {
    unsigned u = k * k * c, pairs_n = u * (u + 1) / 2;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * D * pairs_n * leaves) return;
    unsigned leaf = (unsigned)(t % leaves), pr = (unsigned)((t / leaves) % pairs_n);
    u64 ms = t / leaves / pairs_n;
    unsigned d = (unsigned)(ms % D);
    u64 item = ms / D;
    unsigned i = (unsigned)((__dsqrt_rn(8.0 * pr + 1.0) - 1.0) / 2.0);
    while (i * (i + 1) / 2 > pr) --i;
    while ((i + 1) * (i + 2) / 2 <= pr) ++i;
    unsigned j = pr - i * (i + 1) / 2;
    unsigned ci = i % c, ki = i / c, cj = j % c, kj = j / c;
    u64 a = (u64)leaf * CC_LEAF, end = min(a + CC_LEAF, patches);
    double re[4] = {0.0, 0.0, 0.0, 0.0}, im[4] = {0.0, 0.0, 0.0, 0.0};
    for (u64 q = a; q < end; ++q) {
        unsigned py = (unsigned)(q / cols), px = (unsigned)(q % cols);
        float2 fu = cb_ld(x, kind, item, c, ci, r0 + py + ki / k, c0 + px + ki % k, d, H, W, D);
        float2 fv = cb_ld(x, kind, item, c, cj, r0 + py + kj / k, c0 + px + kj % k, d, H, W, D);
        double p = fu.x, s0 = fu.y, r = fv.x, s = fv.y;
        int l = (int)((q - a) % 4);
        re[l] += p * r + s0 * s;
        im[l] += s0 * r - p * s;
    }
    buf[((ms * leaves) + leaf) * pairs_n + pr] = make_double2((re[0] + re[1]) + (re[2] + re[3]),
                                                            (im[0] + im[1]) + (im[2] + im[3]));
}

// The block-parallel Householder reduction of eg_tridiag (reflectors recorded): the scalar
// reductions on thread 0 in the host's order, every vector and matrix element on its own thread.
__device__ void ec_tridiag(const Eg& g, double* sh) {
    int n = g.n, tid = threadIdx.x, nt = blockDim.x;
    for (int k = 0; k + 2 < n; ++k) {
        int m = n - k - 1;
        if (tid == 0) {
            double scale = 0.0;
            for (int i = k + 1; i < n; ++i) scale = fmax(scale, cabs64(g.b[i * n + k]));
            sh[0] = scale;
            if (scale != 0.0) {
                double r2 = 0.0;
                for (int t = 0; t < m; ++t) {
                    g.u[t] = g.b[(k + 1 + t) * n + k];
                    r2 += cnorm(cdivr(g.u[t], scale));
                }
                double r = scale * __dsqrt_rn(r2);
                double2 alpha = g.u[0];
                double aa = cabs64(alpha);
                double2 phi = aa > 0.0 ? cdivr(alpha, aa) : cone();
                g.u[0] = cadd(alpha, cs(phi, r));
                sh[1] = 1.0 / (r * (r + aa));
                sh[2] = r;
                sh[3] = phi.x;
                sh[4] = phi.y;
            } else {
                g.hb[k] = 0.0;
            }
        }
        __syncthreads();
        if (sh[0] == 0.0) { __syncthreads(); continue; }
        double beta = sh[1];
        for (int i = tid; i < m; i += nt) {
            double2 acc = cz();
            const double2* row = g.b + (k + 1 + i) * n + k + 1;
            for (int j = 0; j < m; ++j) acc = cadd(acc, cmul(row[j], g.u[j]));
            g.p[i] = sc(beta, acc);
        }
        __syncthreads();
        if (tid == 0) {
            double up = LA_NZ;
            for (int i = 0; i < m; ++i) up += cmul(cconj(g.u[i]), g.p[i]).x;
            sh[5] = 0.5 * beta * up;
        }
        __syncthreads();
        double h = sh[5];
        for (int i = tid; i < m; i += nt) g.p[i] = csub(g.p[i], sc(h, g.u[i]));
        __syncthreads();
        for (int e = tid; e < m * m; e += nt) {
            int i = e / m, j = e % m;
            double2* x = &g.b[(k + 1 + i) * n + k + 1 + j];
            *x = csub(*x, cadd(cmul(g.u[i], cconj(g.p[j])), cmul(g.p[i], cconj(g.u[j]))));
        }
        for (int t = tid; t < m; t += nt) g.hv[k * n + t] = g.u[t];
        __syncthreads();
        if (tid == 0) {
            double2 nr = cs(cneg(make_double2(sh[3], sh[4])), sh[2]);
            g.b[(k + 1) * n + k] = nr;
            g.b[k * n + k + 1] = cconj(nr);
            g.hb[k] = beta;
        }
        for (int i = k + 2 + tid; i < n; i += nt) { g.b[i * n + k] = cz(); g.b[k * n + i] = cz(); }
        __syncthreads();
    }
}

// Classical Gram-Schmidt of z against the np rows of prev (Eigh::top_subspace's orthogonalise):
// every projection from the same z, a thread per row, then a thread per element subtracts them
// in row order. p holds the np projections.
__device__ void ec_orth(double* z, const double* prev, int np, int n, double* p) {
    int tid = threadIdx.x, nt = blockDim.x;
    for (int r = tid; r < np; r += nt) {
        const double* q = prev + (u64)r * n;
        double s = LA_NZ;
        for (int i = 0; i < n; ++i) s += q[i] * z[i];
        p[r] = s;
    }
    __syncthreads();
    for (int i = tid; i < n; i += nt) {
        double x = z[i];
        for (int r = 0; r < np; ++r) x -= p[r] * prev[(u64)r * n + i];
        z[i] = x;
    }
    __syncthreads();
}

// z over its largest magnitude (unit: over its norm), as eg_inv_scale: the max is folded across
// the block (exact in any order), the norm stays a serial sum on thread 0.
__device__ void ec_scale(double* z, int n, bool unit) {
    __shared__ double part[32];
    int tid = threadIdx.x, nt = blockDim.x;
    double m = 0.0;
    if (unit) {
        if (tid == 0) {
            m = LA_NZ;
            for (int i = 0; i < n; ++i) m += z[i] * z[i];
            part[0] = __dsqrt_rn(m);
        }
    } else {
        for (int i = tid; i < n; i += nt) m = fmax(m, fabs(z[i]));
        for (int o = 16; o > 0; o >>= 1) m = fmax(m, __shfl_down_sync(0xffffffffu, m, o));
        if ((tid & 31) == 0) part[tid >> 5] = m;
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < (nt + 31) / 32; ++w) m = fmax(m, part[w]);
            part[0] = m;
        }
    }
    __syncthreads();
    m = part[0];
    if (m > 0.0) for (int i = tid; i < n; i += nt) z[i] /= m;
    __syncthreads();
}

// inverse_iteration of vector `seed` against the np earlier ones, over the block: the
// factorisation and solves on thread 0, the orthogonalisations and scalings block-wide.
__device__ void ec_inverse(const EgTop& t, const double* e, int n, double lam, int seed,
                           const double* prev, int np, double* p) {
    bool lead = threadIdx.x == 0;
    if (lead) eg_inv_lu(t, e, n, lam, seed, 1);
    __syncthreads();
    ec_orth(t.z, prev, np, n, p);
    for (int it = 0; it < 3; ++it) {
        if (lead) eg_inv_solve(t, n, 1);
        __syncthreads();
        ec_orth(t.z, prev, np, n, p);
        ec_orth(t.z, prev, np, n, p);
        ec_scale(t.z, n, false);
    }
    ec_scale(t.z, n, true);
}

// One block per mat: top_subspace of the Gram g (n = u), the projector written over g, and the
// correlation r (span^2 C^2). Scratch per mat: 3 n^2 complex, n^2 + 10 n doubles.
extern "C" __global__ void __launch_bounds__(EC_CALIB_THREADS) ec_calib(double2* g, double2* r, double2* scratch, double* rs,
                                    unsigned c, unsigned k, double rel, unsigned D, int* status,
                                    int* keep_out) {
    __shared__ double sh[8];
    __shared__ int flag[2];
    unsigned u = k * k * c, span = 2 * k - 1;
    u64 ms = blockIdx.x, nn = (u64)u * u;
    int n = (int)u, tid = threadIdx.x, nt = blockDim.x;
    double2 *gm = g + ms * nn, *s = scratch + ms * (3 * nn + 2 * u);
    double* f = rs + ms * (nn + 10 * (u64)u);
    Eg eg = {s, s + 3 * nn, s + 3 * nn + u, s + nn, f + nn, f + nn + u, 1, n};
    double2* vecs = s + 2 * nn;
    double *zs = f, *d = f + nn + 2 * u, *lams = d + u;
    EgTop t = {d, d + 2 * u, d + 3 * u, d + 4 * u, d + 5 * u, d + 6 * u, 0};
    if (tid == 0) flag[0] = 0;
    __syncthreads();
    for (u64 e = tid; e < nn; e += nt) {
        int i = (int)(e / u), j = (int)(e % u);
        if (j > i) continue;
        double2 x = gm[e];
        if (!cfinite(x)) { flag[0] = 1; continue; }
        eg.b[i * n + j] = x;
        eg.b[j * n + i] = cconj(x);
    }
    __syncthreads();
    if (flag[0]) {
        if (tid == 0) atomicMax(&status[ms / D], EG_NONFINITE);
        return;
    }
    for (int i = tid; i < n; i += nt) eg.b[i * n + i].y = 0.0;
    __syncthreads();
    ec_tridiag(eg, sh);
    if (tid == 0) {
        double2 ph = cone();
        for (int q = 0; q < n; ++q) {
            d[q] = eg.b[q * n + q].x;
            eg.u[q] = ph;
            eg.e[q] = 0.0;
            if (q + 1 < n) {
                double2 sv = eg.b[(q + 1) * n + q];
                double rr = cabs64(sv);
                eg.e[q] = rr;
                if (rr > 0.0) ph = cmul(ph, cdivr(sv, rr));
            }
        }
        double top = eg_kth(d, eg.e, n, n - 1, 1);
        int above = n - eg_below(d, eg.e, n, eg_keep_threshold(rel, top, n), 1);
        flag[1] = max(above, 1);
        lams[0] = top;
    }
    __syncthreads();
    int keep = flag[1];
    for (int j = 1 + tid; j < keep; j += nt) lams[j] = eg_kth(d, eg.e, n, n - 1 - j, 1);
    __syncthreads();
    double* pj = d + 7 * u;
    // A vector's factors and iterate in shared memory when they fit: thread 0's solves are a
    // dependent chain, and global latency on it dominated the calibration.
    __shared__ double es[6 * EC_SHARED_N];
    bool fast = n <= EC_SHARED_N;
    if (fast) {
        t.ia = es;
        t.ic = es + n;
        t.ib = es + 2 * n;
        t.ib2 = es + 3 * n;
        t.sw = es + 4 * n;
    }
    for (int j = 0; j < keep; ++j) {
        double* row = zs + (u64)j * n;
        t.z = fast ? es + 5 * n : row;
        ec_inverse(t, eg.e, n, lams[j], j, zs, j, pj);
        if (fast) {
            for (int i = tid; i < n; i += nt) row[i] = t.z[i];
            __syncthreads();
        }
    }
    if (tid == 0) keep_out[ms] = keep;
    __syncthreads();
    for (int j = tid; j < keep; j += nt) eg_back(eg, zs + (u64)j * n, vecs + (u64)j * n, 1);
    __syncthreads();
    for (u64 e = tid; e < nn; e += nt) {
        int i = (int)(e / u), j = (int)(e % u);
        double2 acc = cz();
        for (int q = keep - 1; q >= 0; --q) acc = cadd(acc, cmul(vecs[q * n + i], cconj(vecs[q * n + j])));
        gm[e] = acc;
    }
    __syncthreads();
    double scale = 1.0 / (double)(k * k);
    u64 cc = (u64)c * c, total = (u64)span * span * cc;
    double2* rm = r + ms * total;
    for (u64 e = tid; e < total; e += nt) {
        unsigned dd = (unsigned)(e % c), ch = (unsigned)((e / c) % c);
        u64 slot = e / cc;
        int sy = (int)(slot / span), sx = (int)(slot % span);
        double2 acc = cz();
        for (unsigned a = 0; a < k * k; ++a) {
            int by = sy - (int)(k - 1) + (int)(a / k), bx = sx - (int)(k - 1) + (int)(a % k);
            if (by < 0 || by >= (int)k || bx < 0 || bx >= (int)k) continue;
            unsigned bb = (unsigned)by * k + (unsigned)bx;
            acc = cadd(acc, cs(gm[(u64)(a * c + ch) * u + bb * c + dd], scale));
        }
        rm[e] = acc;
    }
}

// T[mat, y, i] = sum_dy wy[y, dy] r[mat, dy, i] for i over span C^2.
extern "C" __global__ void ec_rows(const double2* r, const double2* wy, double2* tt, u64 mats,
                                   unsigned H, unsigned span, unsigned c) {
    u64 s2 = (u64)span * c * c, t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mats * H * s2) return;
    u64 i = t % s2, y = (t / s2) % H, ms = t / s2 / H;
    const double2* rm = r + ms * span * s2;
    double2 acc = cz();
    for (unsigned dy = 0; dy < span; ++dy) acc = cadd(acc, cmul(wy[y * span + dy], rm[dy * s2 + i]));
    tt[t] = acc;
}

// One pixel per loop step of a fixed thread count `nt` (the scratch stride): the twiddled matrix,
// its top eigenpair, the weight and the phase of coil 0; the maps (wide: complex128).
extern "C" __global__ void ec_pixel(const double2* tt, const double2* wx, u64 mats, unsigned H,
                                    unsigned W, unsigned D, unsigned span, unsigned c, double et,
                                    unsigned wide, void* maps, double2* zs, double* fs, u64 nt,
                                    int* status) {
    u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nt) return;
    u64 st = nt, cc = (u64)c * c, s2 = span * cc;
    double2* z = zs + tid;
    double* f = fs + tid;
    double2 *m = z, *v = z + cc * st, *hv = z + 2 * cc * st, *b = z + 3 * cc * st;
    double2 *uu = z + 4 * cc * st, *pp = uu + c * st, *top = pp + c * st;
    double* w = f;
    Eg eg = {b, uu, pp, hv, w + c * st, w + 2 * c * st, st, (int)c};
    double* dd = w + 3 * c * st;
    EgTop et_ = {dd, dd + c * st, dd + 2 * c * st, dd + 3 * c * st, dd + 4 * c * st,
                 dd + 5 * c * st, dd + 6 * c * st};
    for (u64 px = tid; px < mats * H * W; px += nt) {
        unsigned x = (unsigned)(px % W), y = (unsigned)((px / W) % H);
        u64 ms = px / W / H;
        const double2* trow = tt + (ms * H + y) * s2;
        for (u64 i = 0; i < cc; ++i) {
            double2 acc = cz();
            for (unsigned dx = 0; dx < span; ++dx) acc = cadd(acc, cmul(wx[x * span + dx], trow[dx * cc + i]));
            AT(m, i) = acc;
        }
        double lam;
        int bad;
        if (c <= EC_FULL_MAX) {
            bad = eg_run(eg, m, st, w, v);
            lam = AT(w, c - 1);
            for (unsigned ch = 0; ch < c; ++ch) AT(top, ch) = AT(v, ch * c + c - 1);
        } else {
            bad = eg_top(eg, et_, m, st, top, st, &lam);
        }
        if (bad) { atomicMax(&status[ms / D], bad); continue; }
        double wt = la_clamp((lam - et) / (1.0 - et), 0.0, 1.0);
        double2 rf = AT(top, 0);
        double arf = cabs64(rf);
        double2 ph = arf > 0.0 ? cdivr(cconj(rf), arf) : cone();
        u64 item = ms / D, sl = ms % D;
        for (unsigned ch = 0; ch < c; ++ch) {
            double2 o = cs(cmul(AT(top, ch), ph), wt);
            float re = __double2float_rn(o.x), im = __double2float_rn(o.y);
            u64 e = (((item * c + ch) * H + y) * W + x) * D + sl;
            if (wide) ((double2*)maps)[e] = make_double2((double)re, (double)im);
            else ((float2*)maps)[e] = make_float2(re, im);
        }
    }
}

// The fraction of nonzero complex64 ACS samples over all coils and slices; one block per item.
extern "C" __global__ void ec_fraction(const void* x, unsigned kind, unsigned c, unsigned H,
                                       unsigned W, unsigned D, unsigned r0, unsigned ah,
                                       unsigned c0, unsigned aw, float* out) {
    __shared__ unsigned long long hits;
    if (threadIdx.x == 0) hits = 0;
    __syncthreads();
    u64 item = blockIdx.x, total = (u64)c * ah * aw * D, mine = 0;
    for (u64 e = threadIdx.x; e < total; e += blockDim.x) {
        unsigned d = (unsigned)(e % D), xx = (unsigned)((e / D) % aw);
        unsigned y = (unsigned)((e / D / aw) % ah), ch = (unsigned)(e / D / aw / ah);
        float2 v = cb_ld(x, kind, item, c, ch, r0 + y, c0 + xx, d, H, W, D);
        mine += (v.x != 0.0f || v.y != 0.0f);
    }
    atomicAdd(&hits, (unsigned long long)mine);
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 tot = total > 0 ? total : 1;
        out[item] = __fdiv_rn(__ull2float_rn(hits), __ull2float_rn(tot));
    }
}
