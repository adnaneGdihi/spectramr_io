// ESPIRiT calibration, part 3: after ec_calib's kept vectors z, the back-transform (eg_back),
// the projector and the kernel correlation, each spread over the grid. A warp per kept vector
// applies the reflectors: every lane folds the same serial dot in the host's order (so every
// lane holds the host's bits) and the lanes split the update. Projector and correlation are a
// thread per output element with ec_calib's former per-element loops.

// A warp per (mat, j < keep[mat]): vecs[j] = Q (phases * z[j]).
extern "C" __global__ void ec_back(double2* scratch, const double* rs, const int* keep,
                                   unsigned u, u64 mats) {
    u64 w = ((u64)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31, n = (int)u;
    if (w >= mats * u) return;
    u64 ms = w / u, nn = (u64)u * u;
    int j = (int)(w % u);
    if (j >= keep[ms]) return;
    const double2* s = ec_s(scratch, ms, u);
    const double* f = ec_f((double*)rs, ms, u);
    const double2 *ph = s + 3 * nn, *hv = s + nn;
    const double *z = f + (u64)j * n, *hb = f + nn + u;
    double2* v = (double2*)s + 2 * nn + (u64)j * n;
    for (int q = lane; q < n; q += 32) v[q] = cs(ph[q], z[q]);
    __syncwarp();
    for (int q = n - 3; q >= 0; --q) {
        double beta = hb[q];
        if (beta == 0.0) continue;
        int m = n - q - 1;
        const double2* h = hv + (u64)q * n;
        double2 acc = cz();
        for (int i = 0; i < m; ++i) acc = cadd(acc, cmul(cconj(h[i]), v[q + 1 + i]));
        double2 tt = sc(beta, acc);
        __syncwarp();
        for (int i = lane; i < m; i += 32) v[q + 1 + i] = csub(v[q + 1 + i], cmul(tt, h[i]));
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
