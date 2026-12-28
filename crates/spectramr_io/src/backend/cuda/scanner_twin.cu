// Scanner twin on the device: kernels/scanner_twin's S_l, readout sum, phase-encode sum and noise.
// Prepended with runtime/rng.cu (normal_f32, so the noise is the host's draw for draw).

#define TWO_PI_D 6.283185307179586476925286766559

// Position of object cell j on an axis of n pixels, in units of the field of view.
__device__ __forceinline__ double position(u32 j, u32 n, u32 os) {
    return (((double)j + 0.5) / os - (double)(n / 2) - 0.5) / n;
}

// (cos, sin) of -2 pi cycles.
__device__ __forceinline__ void phasor(double cycles, double* c, double* s) {
    cycles -= rint(cycles);
    sincos(-TWO_PI_D * cycles, s, c);
}

extern "C" __global__ void st_signal(const double* reps, const double* lines, const float* t1_ms,
                                     const float* t2_ms, const float* pd, const float* adc,
                                     const float* ppm, const float* b0, const float* b1,
                                     float* S, int* status, u32 ncell, u32 nrep, u32 nline,
                                     u32 adc_known, double te, const double* b_lines,
                                     const float* tensor) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncell) return;
    float v[7] = {t1_ms[i], t2_ms[i], pd[i], adc[i], ppm[i], b0[i], b1[i]};
    int flag = 0;
    for (int k = 0; k < 7; ++k) if (!isfinite(v[k])) flag |= 1;
    for (int k = 0; tensor && k < 6; ++k) if (!isfinite(tensor[(size_t)k * ncell + i])) flag |= 1;
    if (pd[i] < 0.0f) flag |= 1;
    if (pd[i] > 0.0f && !(t1_ms[i] > 0.0f && t2_ms[i] > 0.0f)) flag |= 2;
    float* out = S + (size_t)i * nline;
    if (flag || !(pd[i] > 0.0f)) {
        if (flag) atomicOr(status + 1, flag);
        for (u32 l = 0; l < nline; ++l) out[l] = 0.0f;
        return;
    }
    double t1 = (double)t1_ms[i] * 1e-3, t2 = (double)t2_ms[i] * 1e-3, scale = (double)b1[i];
    double e_te = exp(-te / t2), mz = 1.0, e_a = 0.0, e_b = 0.0, tau0 = -1.0, tr0 = -1.0;
    float lo = 3.4e38f, hi = 0.0f;
    u32 l = 0;
    for (u32 rep = 0; rep < nrep; ++rep) {
        const double* p = reps + 4 * rep;
        double a = p[0] * scale * (TWO_PI_D / 360.0), r = p[1] * scale * (TWO_PI_D / 360.0);
        if (p[2] != tau0 || p[3] != tr0) {
            tau0 = p[2]; tr0 = p[3];
            e_a = exp(-tau0 / t1);
            e_b = exp(-(tr0 - tau0) / t1);
        }
        while (l < nline && (u32)lines[2 * l] == rep) {
            double half = sin(0.5 * r);
            double b = adc_known ? lines[2 * l + 1] * (double)adc[i] : 0.0;
            if (tensor) {
                b = 0.0;
                for (int k = 0; k < 6; ++k)
                    b += b_lines[6 * l + k] * (double)tensor[(size_t)k * ncell + i];
            }
            float s = (float)((double)pd[i] * fabs(mz * sin(a)) * half * half * e_te * exp(-b));
            out[l++] = s;
            lo = s < lo ? s : lo;
            hi = s > hi ? s : hi;
        }
        mz *= cos(a);
        mz = 1.0 + (mz - 1.0) * e_a;
        mz *= cos(r);
        mz = 1.0 + (mz - 1.0) * e_b;
    }
    // Non-negative floats order as their bit patterns, so atomicMax on the bits is the maximum.
    if (hi > 0.0f) atomicMax(status, __float_as_int((hi - lo) / hi));
}

// sin(pi x) / (pi x), kernels/scanner_twin's `dephased` of one axis.
__device__ __forceinline__ double st_sinc(double x) {
    double a = 0.5 * TWO_PI_D * x;
    return fabs(a) < 1e-9 ? 1.0 : sin(a) / a;
}

// A[row][coil][n] = sum over x of C S_line exp(-(t-TE)/T2) exp(-2 pi i (f (t-TE) + k x)).
extern "C" __global__ void st_readout(const float* S, const float* t2_ms, const float* ppm,
                                      const float* b0, const float2* coils, float2* A, u32 h,
                                      u32 w, u32 nc, u32 nx, u32 nline, u32 line, u32 os,
                                      double dwell, double field, const float* spread) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h * nc * nx) return;
    u32 n = idx % nx, c = (idx / nx) % nc, y = idx / (nx * nc);
    double m = (double)n - (double)(nx / 2);
    float ar = 0.0f, ai = 0.0f;
    size_t cells = (size_t)h * w;
    for (u32 x = 0; x < w; ++x) {
        size_t i = (size_t)y * w + x;
        double amp = (double)S[i * nline + line];
        if (amp == 0.0) continue;
        double f = (double)b0[i] + (double)ppm[i] * 42.577 * field;
        double cs, sn;
        phasor((f * dwell + position(x, nx, os)) * m, &cs, &sn);
        double e = amp * exp(-(m * dwell) / ((double)t2_ms[i] * 1e-3));
        for (u32 a = 0; spread && a < 3; ++a) e *= st_sinc((double)spread[a * cells + i] * m * dwell);
        float zr = (float)(e * cs), zi = (float)(e * sn);
        float2 q = coils[c * cells + i];
        ar += q.x * zr - q.y * zi;
        ai += q.x * zi + q.y * zr;
    }
    A[idx] = make_float2(ar, ai);
}

// out[coil][line][n] = scale * sum over rows y of exp(-2 pi i ky y) A[y][coil][n], for the
// `count` lines from `first`.
extern "C" __global__ void st_encode(const float2* A, const long long* rows, float2* out, u32 h,
                                     u32 nc, u32 nx, u32 ny, u32 nline, u32 first, u32 count,
                                     u32 os, double scale) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * count * nx) return;
    u32 n = idx % nx, l = first + (idx / nx) % count, c = idx / (nx * count);
    double m = (double)(rows[l] - (long long)(ny / 2));
    double ar = 0.0, ai = 0.0;
    for (u32 y = 0; y < h; ++y) {
        double cs, sn;
        phasor(m * position(y, ny, os), &cs, &sn);
        float2 v = A[((size_t)y * nc + c) * nx + n];
        ar += cs * v.x - sn * v.y;
        ai += cs * v.y + sn * v.x;
    }
    out[((size_t)c * nline + l) * nx + n] = make_float2((float)(ar * scale), (float)(ai * scale));
}

extern "C" __global__ void st_noise(float2* out, const long long* rows, const long long* passes,
                                    u32 nc, u32 nline, u32 nx, u32 ny, u32 k0, u32 k1, float std) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * nline * nx) return;
    u32 n = idx % nx, l = (idx / nx) % nline, c = idx / (nx * nline);
    u64 at = (((u64)passes[l] * nc + c) * ny + (u64)rows[l]) * nx + n;
    float2 v = out[idx];
    v.x = __fadd_rn(v.x, __fmul_rn(std, normal_f32(k0, k1, 2 * at)));
    v.y = __fadd_rn(v.y, __fmul_rn(std, normal_f32(k0, k1, 2 * at + 1)));
    out[idx] = v;
}
