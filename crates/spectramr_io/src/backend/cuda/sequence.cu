// The sequence engine on the device: kernels/sequence's rotation, routes, concomitant phase and
// readout sums. Amplitudes are (state, slot, i) of the `n` occupied cells; `at[i]` is the cell of the
// maps, which hold empty cells too.
// Prepended with runtime/rng.cu (normal_f32, so the noise is the host's draw for draw).

#define TWO_PI_D 6.283185307179586476925286766559
#define GAMMA_D 42.576e6

__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ double sq_position(u32 j, u32 n, u32 os) {
    return (((double)j + 0.5) / os - (double)(n / 2) - 0.5) / n;
}

struct Place {
    u32 w, ny, nx, os;
    double fy, fx, z, field;
    u32 axis;  // 0..2, or 3 for no concomitant field
};

// The host's table [w, ny, nx, os, fy, fx, z, field, axis].
__device__ __forceinline__ Place read_place(const double* v) {
    Place p = {(u32)v[0], (u32)v[1], (u32)v[2], (u32)v[3], v[4], v[5], v[6], v[7], (u32)v[8]};
    return p;
}

// The scanner position of cell i; `pose` is [R row by row, d] of a moved object, or null.
__device__ __forceinline__ void place(const Place& p, u32 i, const double* pose, double* r) {
    double h[3] = {sq_position(i % p.w, p.nx, p.os) * p.fx,
                   sq_position(i / p.w, p.ny, p.os) * p.fy, p.z};
    for (u32 a = 0; a < 3; ++a) {
        r[a] = pose ? pose[3 * a] * h[0] + pose[3 * a + 1] * h[1] + pose[3 * a + 2] * h[2] +
                          pose[9 + a]
                    : h[a];
    }
}

// Where a nonlinear gradient encodes the cell at r: `warp` (9, cell) begins with the
// displacement, m; null for linear gradients.
__device__ __forceinline__ void encoded(const float* warp, u32 i, u32 ncell, double* r) {
    if (!warp) return;
    for (u32 a = 0; a < 3; ++a) r[a] += (double)warp[(size_t)a * ncell + i];
}

// The b value the cell sees: the tensor [xx, yy, zz, xy, xz, yz] weighed by J J^T of the
// nonlinearity, rows 3..9 of `warp` (the off-diagonals stored doubled).
__device__ __forceinline__ double weighting(const float* warp, u32 i, u32 ncell, double b,
                                            const double* bt) {
    if (!warp) return b;
    double sum = 0.0;
    for (u32 a = 0; a < 6; ++a) sum += (double)warp[(size_t)(3 + a) * ncell + i] * bt[a];
    return sum > 0.0 ? sum : 0.0;
}

// The phase a coherence has gathered stays with its spins when the object moves:
// F e^(-2 pi i (K.r + f tau)) is the same before and after. `keys` holds [kx, ky, kz, tau].
extern "C" __global__ void sq_pose(float2* amp, const int* at, u32 occupied, const float* b0_old,
                                   const float* b0_new, const double* keys, u32 ncell,
                                   u32 states, const double* old_pose, const double* new_pose,
                                   const double* table, const float* old_warp,
                                   const float* new_warp) {
    u32 o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= occupied) return;
    u32 i = (u32)at[o];
    Place p = read_place(table);
    double ro[3], rn[3];
    place(p, i, old_pose, ro);
    place(p, i, new_pose, rn);
    encoded(old_warp, i, ncell, ro);
    encoded(new_warp, i, ncell, rn);
    double df = (double)b0_new[i] - (double)b0_old[i];
    for (u32 k = 0; k < states; ++k) {
        const double* v = keys + 4 * (size_t)k;
        double turns = v[0] * (ro[0] - rn[0]) + v[1] * (ro[1] - rn[1]) + v[2] * (ro[2] - rn[2]) -
                       v[3] * df;
        double s, c;
        sincos(-TWO_PI_D * (turns - rint(turns)), &s, &c);
        float2 e = make_float2((float)c, (float)s), ec = make_float2((float)c, (float)-s);
        float2 *a = amp + 3 * (size_t)k * occupied + o, *b = a + occupied, *z = b + occupied;
        *a = cmul(*a, e);
        *b = cmul(*b, ec);
        *z = cmul(*z, e);
    }
}

// gamma (|B| - B0 - G.r), Hz.
__device__ double sq_field(const double* g, const double* r, const Place& p) {
    if (p.axis > 2) return 0.0;
    double along = GAMMA_D * p.field + g[0] * r[0] + g[1] * r[1] + g[2] * r[2], across = 0.0;
    for (u32 q = 0; q < 3; ++q) {
        if (q == p.axis) continue;
        double v = g[q] * r[p.axis] - 0.5 * g[p.axis] * r[q];
        across += v * v;
    }
    double size = sqrt(along * along + across);
    return along > 0.0 ? across / (size + along) : size - along;
}

extern "C" __global__ void sq_check(const float* t1, const float* t2, const float* pd,
                                    const float* adc, const float* ppm, const float* b0,
                                    const float* b1, const float* t2p, int* status, u32 ncell) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncell) return;
    int flag = 0;
    float v[7] = {t1[i], t2[i], pd[i], adc[i], ppm[i], b0[i], b1[i]};
    for (int k = 0; k < 7; ++k) if (!isfinite(v[k])) flag |= 1;
    if (pd[i] < 0.0f) flag |= 1;
    if (pd[i] > 0.0f && !(t1[i] > 0.0f && t2[i] > 0.0f)) flag |= 2;
    if (t2p && !(t2p[i] > 0.0f)) flag |= 4;
    if (flag) atomicOr(status, flag);
}

// The equilibrium: Z of the state at the centre is 1.
extern "C" __global__ void sq_start(float2* amp, u32 occupied) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= occupied) return;
    amp[i] = amp[occupied + i] = make_float2(0.0f, 0.0f);
    amp[2 * (size_t)occupied + i] = make_float2(1.0f, 0.0f);
}

// Adds the cycles of nodes[first..end) ([s, gx, gy, gz]) to `cycles` of the cells `at`, zeroed first
// if `reset`.
extern "C" __global__ void sq_cycles(double* cycles, const double* nodes, const int* at,
                                     u32 occupied, u32 first, u32 end, u32 reset,
                                     const double* table, const double* pose) {
    u32 o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= occupied) return;
    u32 i = (u32)at[o];
    Place p = read_place(table);
    double sum = reset ? 0.0 : cycles[i];
    if (p.axis < 3) {
        double r[3];
        place(p, i, pose, r);
        for (u32 n = first; n < end; ++n) {
            const double* v = nodes + 4 * (size_t)n;
            if (v[0] > 0.0) sum += v[0] * sq_field(v + 1, r, p);
        }
    }
    cycles[i] = sum;
}

// Coils one thread sums together: they share the phase and the decay of a cell.
#define COIL_GROUP 8

// Samples [first, first + count) of one readout for one coherence, summed along each object row
// into rows[y][n][coil]. `k` holds [kx, ky, kz, weight, t] per sample. A thread is (coil group,
// row, sample): one per output sample alone would leave most of the device idle.
extern "C" __global__ void sq_readout(const float2* amp, const float* t2, const float* pd,
                                      const float* adc, const float* ppm, const float* b0,
                                      const float* t2p, const double* cycles,
                                      const float2* coils, const double* k, double2* rows,
                                      u32 ncell, u32 nc, u32 first, u32 count, double tau,
                                      double b, double mid, double gx, double gy, double gz,
                                      double turn, const double* table, const double* pose,
                                      const float* warp, double bxx, double byy, double bzz,
                                      double bxy, double bxz, double byz,
                                      const float* spread) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    Place p = read_place(table);
    u32 ny = ncell / p.w, group = idx / (ny * count);
    if (group * COIL_GROUP >= nc) return;
    u32 y = (idx / count) % ny, m = idx % count, c0 = group * COIL_GROUP;
    u32 here = nc - c0 < COIL_GROUP ? nc - c0 : COIL_GROUP;
    const double* v = k + 5 * (size_t)(first + m);
    double re[COIL_GROUP] = {0.0}, im[COIL_GROUP] = {0.0};
    double g[3] = {gx, gy, gz}, r[3], t = v[4];
    double bt[6] = {bxx, byy, bzz, bxy, bxz, byz};
    for (u32 i = y * p.w; v[3] != 0.0 && i < (y + 1) * p.w; ++i) {
        float2 a = amp[i];
        if (!(pd[i] > 0.0f) || (a.x == 0.0f && a.y == 0.0f)) continue;
        place(p, i, pose, r);
        double f = (double)b0[i] + (double)ppm[i] * 42.577 * p.field;
        double across = sq_field(g, r, p);  // at the spin's position, not its encoded one
        encoded(warp, i, ncell, r);
        double cyc = v[0] * r[0] + v[1] * r[1] + v[2] * r[2] + f * (tau + t) + cycles[i] +
                     across * (t - mid);
        double e = t / ((double)t2[i] * 1e-3) + weighting(warp, i, ncell, b, bt) * (double)adc[i];
        if (t2p) e += fabs(tau + t) / ((double)t2p[i] * 1e-3);
        double left = 1.0;  // the mean phase factor of the spread across the voxel
        for (u32 a = 0; spread && a < 3; ++a) {
            double x = 0.5 * TWO_PI_D * (double)spread[(size_t)a * ncell + i] * (tau + t);
            if (fabs(x) >= 1e-9) left *= sin(x) / x;
        }
        // The phase is reduced in double; float32 then holds its sine, cosine and the decay to
        // the precision of the amplitudes.
        float s, cs, size = (float)((double)pd[i] * exp(-e) * left);
        sincosf((float)(-TWO_PI_D * (cyc - rint(cyc)) + turn), &s, &cs);
        float zr = size * (a.x * cs - a.y * s), zi = size * (a.x * s + a.y * cs);
        for (u32 c = 0; c < here; ++c) {
            float2 w = coils[(size_t)(c0 + c) * ncell + i];
            re[c] += (double)(w.x * zr - w.y * zi);
            im[c] += (double)(w.x * zi + w.y * zr);
        }
    }
    double2* o = rows + ((size_t)y * count + m) * nc + c0;
    for (u32 c = 0; c < here; ++c) o[c] = make_double2(re[c], im[c]);
}

// Adds the rows of sq_readout to out[coil][first + n]. With `mirror` != 0 the states stand for two
// layers at +-mirror m about the slice position, whose kz phases add to 2 cos.
extern "C" __global__ void sq_sum(const double2* rows, const double* k, float2* out, u32 ny,
                                  u32 nc, u32 total, u32 first, u32 count, double scale,
                                  double mirror) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * count) return;
    u32 c = idx / count, m = idx % count;
    double w = k[5 * (size_t)(first + m) + 3] * scale, re = 0.0, im = 0.0;
    if (w == 0.0) return;
    if (mirror != 0.0) w *= 2.0 * cos(TWO_PI_D * k[5 * (size_t)(first + m) + 2] * mirror);
    for (u32 y = 0; y < ny; ++y) {
        double2 v = rows[((size_t)y * count + m) * nc + c];
        re += v.x;
        im += v.y;
    }
    float2* o = out + (size_t)c * total + first + m;
    o->x += (float)(re * w);
    o->y += (float)(im * w);
}

extern "C" __global__ void sq_noise(float2* out, const float* std, u32 nc, u32 total, u32 seed_lo,
                                    u32 seed_hi) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * total) return;
    float s = std[idx % total];
    u64 at = idx;
    float2 v = out[idx];
    v.x = __fadd_rn(v.x, __fmul_rn(s, normal_f32(seed_lo, seed_hi, 2 * at)));
    v.y = __fadd_rn(v.y, __fmul_rn(s, normal_f32(seed_lo, seed_hi, 2 * at + 1)));
    out[idx] = v;
}
