// The readouts of the sequence engine as matrix products. A readout samples
//   s(c, m) = sum_i C(c, i) L(i) E(i, m),
// L a cell's signal at the first sample and E what the following samples add: the moment and the
// time gathered since. Readouts of one waveform share E, so the lines L of many of them meet
// (C E) in one GEMM, of doubles: single sums over the cells are off by 5e-6 of the largest sample.
// Follows sequence.cu and step.cu in the module's source.

// A line: the amplitudes `sq_see` left in `seen`, times the density, the decay and the phase at the
// first sample `v` = [kx, ky, kz, weight, t]. The arguments are those of `sq_readout`.
extern "C" __global__ void sq_line(double2* line, const float2* seen, const int* at, u32 occupied, const float* t2,
                                   const float* pd, const float* adc, const float* ppm,
                                   const float* b0, const double* cycles, const double* v,
                                   u32 ncell, double tau, double b, double mid, double gx,
                                   double gy, double gz, double turn, const double* table,
                                   const double* pose, const float* warp, double bxx, double byy,
                                   double bzz, double bxy, double bxz, double byz) {
    u32 o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= occupied) return;
    u32 i = (u32)at[o];
    Place p = read_place(table);
    double g[3] = {gx, gy, gz}, bt[6] = {bxx, byy, bzz, bxy, bxz, byz}, r[3], t = v[4];
    place(p, i, pose, r);
    double f = (double)b0[i] + (double)ppm[i] * 42.577 * p.field;
    double across = sq_field(g, r, p);
    encoded(warp, i, ncell, r);
    double cyc = v[0] * r[0] + v[1] * r[1] + v[2] * r[2] + f * (tau + t) + cycles[i] +
                 across * (t - mid);
    double e = t / ((double)t2[i] * 1e-3) + weighting(warp, i, ncell, b, bt) * (double)adc[i];
    double s, c, size = (double)pd[i] * exp(-e), x = (double)seen[o].x, y = (double)seen[o].y;
    sincos(-TWO_PI_D * (cyc - rint(cyc)) + turn, &s, &c);
    line[o].x = size * (x * c - y * s);
    line[o].y = size * (x * s + y * c);
}

// (C E) of coils [first_coil, first_coil + nc) and samples [skip, skip + count) of the waveform that
// starts at `k`, column-major (coil, sample) by occupied cell. The decay by T2' and the spread across
// the voxel follow |tau + t|, so they are here in full; the caller shares E between equal `tau` then.
extern "C" __global__ void sq_basis(double2* basis, const int* at, u32 occupied, const float* t2,
                                    const float* ppm, const float* b0, const float* t2p,
                                    const float2* coils, const double* k, u32 ncell,
                                    u32 first_coil, u32 nc, u32 skip, u32 count, u32 total,
                                    double tau, double gx, double gy, double gz,
                                    const double* table, const double* pose, const float* warp,
                                    const float* spread) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    u32 o = idx / count, m = idx % count, i = (u32)at[o];
    Place p = read_place(table);
    const double* v = k + 5 * (size_t)(skip + m);
    double g[3] = {gx, gy, gz}, r[3], t = v[4], dt = t - k[4];
    place(p, i, pose, r);
    double f = (double)b0[i] + (double)ppm[i] * 42.577 * p.field + sq_field(g, r, p);
    encoded(warp, i, ncell, r);
    double cyc = (v[0] - k[0]) * r[0] + (v[1] - k[1]) * r[1] + (v[2] - k[2]) * r[2] + f * dt;
    double e = dt / ((double)t2[i] * 1e-3), left = 1.0;
    if (t2p) e += fabs(tau + t) / ((double)t2p[i] * 1e-3);
    for (u32 a = 0; spread && a < 3; ++a) {
        double x = 0.5 * TWO_PI_D * (double)spread[(size_t)a * ncell + i] * (tau + t);
        if (fabs(x) >= 1e-9) left *= sin(x) / x;
    }
    double s, c, size = exp(-e) * left;
    sincos(-TWO_PI_D * (cyc - rint(cyc)), &s, &c);
    double2* out = basis + (size_t)o * nc * count + m;
    for (u32 j = 0; j < nc; ++j) {
        float2 z = coils[(size_t)(first_coil + j) * ncell + i];
        out[j * count].x = size * ((double)z.x * c - (double)z.y * s);
        out[j * count].y = size * ((double)z.x * s + (double)z.y * c);
    }
}

// Adds the products of `lines` lines to out[coil][sample], weighted, or to `total` if there is one.
// `where` holds a line's first row of `samples` and its first sample of `out`; no two lines of a launch
// share a sample. `mirror` is that of `sq_sum`.
extern "C" __global__ void sq_put(const double2* sums, const double* samples, const int* where,
                                  float2* out, double2* total, u32 lines, u32 first_coil, u32 nc, u32 skip,
                                  u32 count, u32 all, double scale, double mirror) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lines * nc * count) return;
    u32 m = idx % count, row = idx / count, c = row % nc, line = row / nc;
    const double* v = samples + 5 * ((size_t)where[2 * line] + skip + m);
    double w = v[3] * scale;
    if (w == 0.0) return;
    if (mirror != 0.0) w *= 2.0 * cos(TWO_PI_D * v[2] * mirror);
    size_t to = (size_t)(first_coil + c) * all + where[2 * line + 1] + skip + m;
    if (total) {
        total[to].x += sums[idx].x * w;
        total[to].y += sums[idx].y * w;
        return;
    }
    out[to].x += (float)(sums[idx].x * w);
    out[to].y += (float)(sums[idx].y * w);
}

extern "C" __global__ void sq_total(const double2* total, float2* out, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i].x += (float)total[i].x;
    out[i].y += (float)total[i].y;
}
