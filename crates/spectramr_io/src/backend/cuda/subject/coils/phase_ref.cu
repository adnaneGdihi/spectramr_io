// CoilCombineTransform head, method phase_reference_rss (coil_head_phase_ref.rs, kspace.rs):
// arrays (B, N, C, H, W) of complex T, a reference (B, S, C, H, W). Per cut of the coils, the
// reference coil of each slice (largest float64 k-space energy, ties to the lowest, NaN wins),
// then per image pixel the cut's RSS (eps 1e-12) carrying the reference coil's float64 phase.

// One thread per (item, slice, coil): sum |k|^2 in float64 in order (Rust's f64 sum from -0).
template <typename T>
__device__ void pr_energy(const T* r, double* e, u64 n, u64 plane) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const T* z = r + t * plane * 2;
    double s = -0.0;
    for (u64 q = 0; q < plane; ++q) {
        double re = (double)z[2 * q], im = (double)z[2 * q + 1];
        s += re * re + im * im;
    }
    e[t] = s;
}

// refs[item, cut, slice] = argmax over the cut's coils (reference_coils' fold).
extern "C" __global__ void pr_refs(const double* e, int* refs, unsigned b, unsigned S,
                                   unsigned C, unsigned split) {
    unsigned cuts = split ? 2 : 1;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * cuts * S) return;
    unsigned sl = (unsigned)(t % S), cut = (unsigned)((t / S) % cuts);
    u64 item = t / S / cuts;
    unsigned lo = cut == 0 ? 0 : split, hi = (split && cut == 0) ? split : C;
    const double* row = e + (item * S + sl) * C;
    unsigned best = 0;
    double be = row[lo];
    for (unsigned i = 1; lo + i < hi; ++i) {
        double v = row[lo + i];
        if (v > be || (isnan(v) && !isnan(be))) { best = i; be = v; }
    }
    refs[t] = (int)best;
}

// y[item, cut, n, pixel] from the coil images a (B, N, C, H*W) of the key.
template <typename T>
__device__ void pr_combine(const T* a, const int* refs, T* y, unsigned b, unsigned N, unsigned C,
                           unsigned S, unsigned split, u64 plane) {
    unsigned cuts = split ? 2 : 1;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)b * cuts * N * plane) return;
    u64 q = t % plane, r = t / plane;
    unsigned n = (unsigned)(r % N), cut = (unsigned)((r / N) % cuts);
    u64 item = r / N / cuts;
    unsigned lo = cut == 0 ? 0 : split, hi = (split && cut == 0) ? split : C;
    T acc = 0;
    for (unsigned g = lo; g < hi; g += 16) {
        T part = 0;
        for (unsigned k = g; k < min(g + 16, hi); ++k) {
            u64 e = ((item * N + n) * C + k) * plane + q;
            T m = hd_abs<T>(a[2 * e], a[2 * e + 1]);
            part = part + m * m;
        }
        acc = g == lo ? part : acc + part;
    }
    T mag = sqrt(acc + (T)1e-12);
    unsigned rc = lo + (unsigned)refs[(item * cuts + cut) * S + n % S];
    u64 e = ((item * N + n) * C + rc) * plane + q;
    double ph = atan2((double)a[2 * e + 1], (double)a[2 * e]), m = (double)mag;
    y[2 * t] = (T)(m * cos(ph));
    y[2 * t + 1] = (T)(m * sin(ph));
}

// reps_stacked per block, the cuts concatenated: out (B, cuts * 2 * N/S, H, W, S) held to X.
template <typename T, typename X>
__device__ void pr_emit(const T* y, X* out, unsigned b, unsigned N, unsigned S, unsigned split,
                        unsigned H, unsigned W) {
    unsigned cuts = split ? 2 : 1, nb = N / S;
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, plane = (u64)H * W;
    if (t >= (u64)b * cuts * N * plane) return;
    u64 q = t % plane, r = t / plane;
    unsigned n = (unsigned)(r % N), cut = (unsigned)((r / N) % cuts);
    u64 item = r / N / cuts;
    unsigned blk = n / S, sl = n % S;
    u64 ch = ((u64)cut * nb + blk) * 2, hws = plane * S, ch_n = (u64)cuts * nb * 2;
    u64 o = (item * ch_n + ch) * hws + q * S + sl;
    out[o] = hd_cvt<X>(rt_canon(y[2 * t]));
    out[o + hws] = hd_cvt<X>(rt_canon(y[2 * t + 1]));
}

// The acquired phase-encode lines of the reference as the (B, 1, H, W, S) u8 label: a line is
// acquired when a value on it is non-zero and none is NaN (|k|^2 in T). `last`: the line runs
// along W.
template <typename T>
__device__ void pr_support(const T* r, unsigned char* out, unsigned b, unsigned S, unsigned C,
                           unsigned H, unsigned W, unsigned last) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned n = last ? W : H, other = last ? H : W;
    if (t >= (u64)b * S * n) return;
    unsigned line = (unsigned)(t % n), sl = (unsigned)((t / n) % S);
    u64 item = t / n / S;
    bool nan = false, nz = false;
    for (unsigned c = 0; c < C; ++c)
        for (unsigned o = 0; o < other; ++o) {
            unsigned y = last ? o : line, x = last ? line : o;
            u64 e = (((item * S + sl) * C + c) * H + y) * W + x;
            T re = r[2 * e], im = r[2 * e + 1], m = re * re + im * im;
            nan |= isnan(m);
            nz |= m > (T)0;
        }
    unsigned char v = (nz && !nan) ? 1 : 0;
    for (unsigned o = 0; o < other; ++o) {
        unsigned y = last ? o : line, x = last ? line : o;
        out[(((item * H) + y) * W + x) * S + sl] = v;
    }
}

extern "C" __global__ void pr_eye(double* a, unsigned b) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < b * 16) a[t] = (t % 16) % 5 == 0 ? 1.0 : 0.0;
}

#define PR_T(TAG, T)                                                                              \
    extern "C" __global__ void pr_energy_##TAG(const T* r, double* e, u64 n, u64 plane) {       \
        pr_energy<T>(r, e, n, plane);                                                             \
    }                                                                                            \
    extern "C" __global__ void pr_combine_##TAG(const T* a, const int* refs, T* y, unsigned b,  \
                                                unsigned N, unsigned C, unsigned S,             \
                                                unsigned split, u64 plane) {                    \
        pr_combine<T>(a, refs, y, b, N, C, S, split, plane);                                      \
    }                                                                                            \
    extern "C" __global__ void pr_emit_##TAG##_f4(const T* y, float* o, unsigned b, unsigned N,  \
                                                  unsigned S, unsigned sp, unsigned H,          \
                                                  unsigned W) {                                  \
        pr_emit<T, float>(y, o, b, N, S, sp, H, W);                                               \
    }                                                                                            \
    extern "C" __global__ void pr_emit_##TAG##_f8(const T* y, double* o, unsigned b, unsigned N, \
                                                  unsigned S, unsigned sp, unsigned H,          \
                                                  unsigned W) {                                  \
        pr_emit<T, double>(y, o, b, N, S, sp, H, W);                                              \
    }                                                                                            \
    extern "C" __global__ void pr_emit_##TAG##_h2(const T* y, unsigned short* o, unsigned b,      \
                                                  unsigned N, unsigned S, unsigned sp,           \
                                                  unsigned H, unsigned W) {                      \
        pr_emit<T, unsigned short>(y, o, b, N, S, sp, H, W);                                      \
    }                                                                                            \
    extern "C" __global__ void pr_support_##TAG(const T* r, unsigned char* o, unsigned b,        \
                                                unsigned S, unsigned C, unsigned H, unsigned W,  \
                                                unsigned last) {                                 \
        pr_support<T>(r, o, b, S, C, H, W, last);                                                 \
    }
PR_T(f4, float)
PR_T(f8, double)
