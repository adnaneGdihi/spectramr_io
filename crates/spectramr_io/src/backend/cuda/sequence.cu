// The sequence engine on the device: kernels/sequence's rotation, routes, concomitant phase and
// readout sums. Amplitudes are (state, slot, cell) for the occupied and empty cells alike.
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

__device__ __forceinline__ void place(const Place& p, u32 i, double* r) {
    r[0] = sq_position(i % p.w, p.nx, p.os) * p.fx;
    r[1] = sq_position(i / p.w, p.ny, p.os) * p.fy;
    r[2] = p.z;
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
                                    const float* b1, const float* t2p, float2* amp, int* status,
                                    u32 ncell) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncell) return;
    int flag = 0;
    float v[7] = {t1[i], t2[i], pd[i], adc[i], ppm[i], b0[i], b1[i]};
    for (int k = 0; k < 7; ++k) if (!isfinite(v[k])) flag |= 1;
    if (pd[i] < 0.0f) flag |= 1;
    if (pd[i] > 0.0f && !(t1[i] > 0.0f && t2[i] > 0.0f)) flag |= 2;
    if (t2p && !(t2p[i] > 0.0f)) flag |= 4;
    if (flag) atomicOr(status, flag);
    amp[i] = amp[ncell + i] = make_float2(0.0f, 0.0f);
    amp[2 * (size_t)ncell + i] = make_float2(1.0f, 0.0f);
}

extern "C" __global__ void sq_rotate(float2* amp, const float* b1, const float* pd, u32 ncell,
                                     u32 states, double flip, double phase) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncell || !(pd[i] > 0.0f)) return;
    double s, c, ps, pc;
    sincos(flip * (double)b1[i] * (TWO_PI_D / 360.0), &s, &c);
    sincos(phase, &ps, &pc);
    float c2 = (float)(0.5 * (1.0 + c)), s2 = (float)(0.5 * (1.0 - c)), sn = (float)s;
    float2 ee = make_float2((float)(pc * pc - ps * ps), (float)(2.0 * pc * ps));
    float2 ie = make_float2((float)-ps, (float)pc), iec = make_float2((float)-ps, (float)-pc);
    for (u32 k = 0; k < states; ++k) {
        float2 *a = amp + 3 * (size_t)k * ncell + i, *b = a + ncell, *z = b + ncell;
        float2 fa = *a, fb = *b, fz = *z;
        float2 ca = make_float2(fa.x, -fa.y), cb = make_float2(fb.x, -fb.y);
        float2 cz = make_float2(fz.x, -fz.y);
        float2 u = cmul(ee, cb), v = cmul(ie, fz), p = cmul(ee, ca), q = cmul(ie, cz);
        *a = make_float2(fa.x * c2 + u.x * s2 - v.x * sn, fa.y * c2 + u.y * s2 - v.y * sn);
        *b = make_float2(fb.x * c2 + p.x * s2 - q.x * sn, fb.y * c2 + p.y * s2 - q.y * sn);
        float2 x = cmul(iec, fa), y = cmul(ie, cb);
        *z = make_float2(fz.x * (c2 - s2) + (x.x + y.x) * 0.5f * sn,
                         fz.y * (c2 - s2) + (x.y + y.y) * 0.5f * sn);
    }
}

// Adds the cycles of nodes[first..end) ([s, gx, gy, gz]) to `cycles`, zeroed first if `reset`.
extern "C" __global__ void sq_cycles(double* cycles, const double* nodes, const float* pd,
                                     u32 ncell, u32 first, u32 end, u32 reset,
                                     const double* table) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncell) return;
    Place p = read_place(table);
    double sum = reset ? 0.0 : cycles[i];
    if (pd[i] > 0.0f && p.axis < 3) {
        double r[3];
        place(p, i, r);
        for (u32 n = first; n < end; ++n) {
            const double* v = nodes + 4 * (size_t)n;
            if (v[0] > 0.0) sum += v[0] * sq_field(v + 1, r, p);
        }
    }
    cycles[i] = sum;
}

// Routes are [src, from, dst, to] with weightings b; next's states are zeroed here.
extern "C" __global__ void sq_route(const float2* amp, float2* next, const float* t1,
                                    const float* t2, const float* adc, const float* pd,
                                    const double* cycles, const int* routes, const float* b,
                                    u32 ncell, u32 first, u32 end, u32 states, double dt) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncell || !(pd[i] > 0.0f)) return;
    for (u32 k = 0; k < 3 * states; ++k) next[(size_t)k * ncell + i] = make_float2(0.0f, 0.0f);
    float e1 = (float)exp(-dt / ((double)t1[i] * 1e-3));
    float e2 = (float)exp(-dt / ((double)t2[i] * 1e-3));
    double s, c, turn = cycles[i];
    sincos(-TWO_PI_D * (turn - rint(turn)), &s, &c);
    float2 xy = make_float2((float)c * e2, (float)s * e2);
    for (u32 n = first; n < end; ++n) {
        const int* r = routes + 4 * (size_t)n;
        float2 v = amp[(3 * (size_t)r[0] + r[1]) * ncell + i];
        v = r[1] == 2 ? make_float2(v.x * e1, v.y * e1) : cmul(v, xy);
        if (b[n] > 1e-3f) {
            float w = (float)exp(-(double)b[n] * (double)adc[i]);
            v.x *= w;
            v.y *= w;
        }
        float2* o = next + (3 * (size_t)r[2] + r[3]) * ncell + i;
        o->x += v.x;
        o->y += v.y;
    }
    next[2 * (size_t)ncell + i].x += 1.0f - e1;
    next[(size_t)ncell + i] = next[i];
}

// One segment of one readout for one coherence, added to out[coil][first + n]. `k` holds
// [kx, ky, kz, weight, t] per sample; thread (coil, sample) sums the object.
extern "C" __global__ void sq_readout(const float2* amp, const float* t2, const float* pd,
                                      const float* adc, const float* ppm, const float* b0,
                                      const float* t2p, const double* cycles,
                                      const float2* coils, const double* k, float2* out,
                                      u32 ncell, u32 nc, u32 total, u32 first, u32 count,
                                      double tau, double b, double mid, double gx, double gy,
                                      double gz, double turn, double scale,
                                      const double* table) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * count) return;
    u32 c = idx / count, n = first + idx % count;
    const double* v = k + 5 * (size_t)n;
    if (v[3] == 0.0) return;
    Place p = read_place(table);
    double g[3] = {gx, gy, gz}, r[3], re = 0.0, im = 0.0, t = v[4];
    for (u32 i = 0; i < ncell; ++i) {
        if (!(pd[i] > 0.0f)) continue;
        float2 a = amp[i];
        place(p, i, r);
        double f = (double)b0[i] + (double)ppm[i] * 42.577 * p.field;
        double cyc = v[0] * r[0] + v[1] * r[1] + v[2] * r[2] + f * (tau + t) + cycles[i] +
                     sq_field(g, r, p) * (t - mid);
        double e = t / ((double)t2[i] * 1e-3) + b * (double)adc[i];
        if (t2p) e += fabs(tau + t) / ((double)t2p[i] * 1e-3);
        double s, cs, m = (double)pd[i] * exp(-e);
        sincos(-TWO_PI_D * (cyc - rint(cyc)) + turn, &s, &cs);
        float2 w = cmul(coils[(size_t)c * ncell + i], a);
        re += m * (w.x * cs - w.y * s);
        im += m * (w.x * s + w.y * cs);
    }
    float2* o = out + (size_t)c * total + n;
    o->x += (float)(re * v[3] * scale);
    o->y += (float)(im * v[3] * scale);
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
