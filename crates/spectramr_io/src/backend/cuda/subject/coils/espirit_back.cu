// ESPIRiT calibration, part 3: after ec_calib's kept vectors z, the back-transform (eg_back),
// the projector and the kernel correlation, each spread over the grid. A warp applies the
// reflectors to `gw` kept vectors: lane l folds the dot of vector l % gw serially in the host's
// order, and the lanes split each vector's update, so gw trades redundant folds (gw = 1, for few
// mats) against warps (gw = 32, for many) with the same bits.

// A warp per (mat, group of gw vectors j < keep[mat]): vecs[j] = Q (phases * z[j]).
extern "C" __global__ void ec_back(double2* scratch, const double* rs, const int* keep,
                                   unsigned u, unsigned gw, u64 mats) {
    u64 w = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32, groups = (u + gw - 1) / gw;
    int lane = threadIdx.x & 31, n = (int)u;
    if (w >= mats * groups) return;
    u64 ms = w / groups, nn = (u64)u * u;
    int j0 = (int)(w % groups) * (int)gw, kp = keep[ms];
    if (j0 >= kp) return;
    int cnt = min((int)gw, kp - j0), mine = j0 + lane % (int)gw;
    const double2* s = ec_s(scratch, ms, u);
    const double* f = ec_f((double*)rs, ms, u);
    const double2 *ph = s + 3 * nn, *hv = s + nn;
    const double* hb = f + nn + u;
    double2* vs = (double2*)s + 2 * nn;
    for (int g = 0; g < cnt; ++g) {
        const double* z = f + (u64)(j0 + g) * n;
        double2* v = vs + (u64)(j0 + g) * n;
        for (int q = lane; q < n; q += 32) v[q] = cs(ph[q], z[q]);
    }
    __syncwarp();
    const double2* v = vs + (u64)mine * n;
    for (int q = n - 3; q >= 0; --q) {
        double beta = hb[q];
        if (beta == 0.0) continue;
        int m = n - q - 1;
        const double2* h = hv + (u64)q * n;
        double2 tt = cz();
        if (mine < kp) {
            double2 acc = cz();
            for (int i = 0; i < m; ++i) acc = cadd(acc, cmul(cconj(h[i]), v[q + 1 + i]));
            tt = sc(beta, acc);
        }
        __syncwarp();
        for (int g = 0; g < cnt; ++g) {
            double2 t;
            t.x = __shfl_sync(0xffffffffu, tt.x, g);
            t.y = __shfl_sync(0xffffffffu, tt.y, g);
            double2* vg = vs + (u64)(j0 + g) * n;
            for (int i = lane; i < m; i += 32) vg[q + 1 + i] = csub(vg[q + 1 + i], cmul(t, h[i]));
        }
        __syncwarp();
    }
}

// A thread per (mat, i, j): g = sum over the kept vectors, smallest first, of v_i conj(v_j).
extern "C" __global__ void ec_proj(double2* g, const double2* scratch, const int* keep,
                                   unsigned u, u64 mats) {
    u64 nn = (u64)u * u, t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mats * nn) return;
    u64 ms = t / nn, e = t % nn;
    int kp = keep[ms];
    if (kp < 0) return;
    const double2* vecs = ec_s((double2*)scratch, ms, u) + 2 * nn;
    u64 i = e / u, j = e % u;
    double2 acc = cz();
    for (int q = kp - 1; q >= 0; --q) acc = cadd(acc, cmul(vecs[q * u + i], cconj(vecs[q * u + j])));
    g[t] = acc;
}

// A thread per (mat, slot, ch, dd) of the correlation r (span^2 C^2) of the projector g.
extern "C" __global__ void ec_corr(const double2* g, double2* r, const int* keep, unsigned c,
                                   unsigned k, u64 mats) {
    unsigned u = k * k * c, span = 2 * k - 1;
    u64 cc = (u64)c * c, total = (u64)span * span * cc;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mats * total) return;
    u64 ms = t / total, e = t % total;
    if (keep[ms] < 0) return;
    const double2* gm = g + ms * (u64)u * u;
    double scale = 1.0 / (double)(k * k);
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
    r[t] = acc;
}
