// ComplementaryRepMasking, cartesian_1d, on the device (transforms/project/rep_masking.rs,
// rep_draw.rs, masks/rep.rs). Element kinds: 0 integer, 1 real float, 2 complex float, 3 float16,
// 4 bfloat16; `es` is the element (or complex part) size in bytes. Products follow
// CoilElem::times: x * {0, 1}, a complex as (re m - im 0, re 0 + im m), halves through float32.

__device__ __forceinline__ float h2f(unsigned short h) {
    unsigned int s = (unsigned int)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0x1fu) return __uint_as_float(s | 0x7f800000u | (m << 13));
    if (e == 0) return __uint_as_float(s) + (s ? -1.0f : 1.0f) * (float)m * 5.9604644775390625e-8f;
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}

// core/half.rs F16::from_f32, for the values x * 0 takes (+-0 or NaN).
__device__ __forceinline__ unsigned short zero_f16(float z) {
    unsigned int b = __float_as_uint(z), a = b & 0x7fffffffu;
    unsigned short sign = (unsigned short)((b >> 16) & 0x8000u);
    if (a > 0x7f800000u) return sign | 0x7e00u | (unsigned short)((a >> 13) & 0x1ffu);
    return sign;
}

__device__ __forceinline__ bool rp_nonzero(const unsigned char* x, unsigned long long e,
                                           unsigned int kind, unsigned int es) {
    if (kind == 2) {
        if (es == 4) {
            float re = ((const float*)x)[2 * e], im = ((const float*)x)[2 * e + 1];
            return sqrt_sum_sq(re, im) > 0.0f;
        }
        double re = ((const double*)x)[2 * e], im = ((const double*)x)[2 * e + 1];
        return __dsqrt_rn(__dadd_rn(__dmul_rn(re, re), __dmul_rn(im, im))) > 0.0;
    }
    if (kind == 1) return es == 4 ? fabsf(((const float*)x)[e]) > 0.0f : fabs(((const double*)x)[e]) > 0.0;
    if (kind == 3) return fabsf(h2f(((const unsigned short*)x)[e])) > 0.0f;
    if (kind == 4) return fabsf(__uint_as_float((unsigned int)((const unsigned short*)x)[e] << 16)) > 0.0f;
    switch (es) {
        case 1: return x[e] != 0;
        case 2: return ((const unsigned short*)x)[e] != 0;
        case 4: return ((const unsigned int*)x)[e] != 0;
        default: return ((const unsigned long long*)x)[e] != 0;
    }
}

// Column support flags (B, S, W) of x (B, C, H, W, S): one thread per element.
extern "C" __global__ void rp_support(const unsigned char* x, unsigned int* flags,
                                      unsigned long long n, unsigned int kind, unsigned int es,
                                      unsigned int h, unsigned int w, unsigned int s, unsigned int c) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n || !rp_nonzero(x, e, kind, es)) return;
    unsigned long long ws = (unsigned long long)w * s, b = e / ((unsigned long long)c * h * ws);
    unsigned int col = (unsigned int)((e / s) % w), sl = (unsigned int)(e % s);
    unsigned int* f = flags + (b * s + sl) * w + col;
    if (*(volatile unsigned int*)f == 0) atomicOr(f, 1u);
}

// rng/draw.rs Sub: the u64s of blocks [index, domain, j] of the stream key, high word first.
struct Sub {
    u32 k0, k1, w[4], j, lane;
    __device__ Sub(u64 key) : k0((u32)key), k1((u32)(key >> 32)), j(0), lane(2) {}
    __device__ u64 next() {
        if (lane == 2) {
            u32 c[4] = {0u, 0u, 7u, j++};  // index 0 of the permutation domain (D_PERM)
            philox(c, k0, k1);
            for (int q = 0; q < 4; ++q) w[q] = c[q];
            lane = 0;
        }
        ++lane;
        return ((u64)w[2 * lane - 2] << 32) | w[2 * lane - 1];
    }
    __device__ u64 below(u64 n) {  // Lemire, no modulo bias
        u64 t = (0ull - n) % n;
        for (;;) {
            u64 x = next();
            if (x * n >= t) return __umul64hi(x, n);
        }
    }
};

// Fisher-Yates from the last position down (Stream::permutation_into).
__device__ void perm(u64 key, u32* p, u32 n) {
    for (u32 t = 0; t < n; ++t) p[t] = t;
    Sub s(key);
    for (u32 t = n > 0 ? n - 1 : 0; t >= 1; --t) {
        u32 j = (u32)s.below((u64)t + 1);
        u32 v = p[t]; p[t] = p[j]; p[j] = v;
    }
}

// One thread per (item, slice): the line pair (masks::rep::pair_1d) from the native perms.
// Scratch per slot: 3 W u32. m1/m2 (B, S, W) bytes; `ach` the achieved R per slot.
extern "C" __global__ void rp_draw(const unsigned int* flags, const u64* keys, unsigned char* m1,
                                   unsigned char* m2, double* ach, int* st, u32* scratch,
                                   unsigned int nb, unsigned int s, unsigned int w, double r,
                                   unsigned int mode, unsigned int lo, unsigned int hi) {
    unsigned int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= nb * s) return;
    const unsigned int* sup = flags + (u64)slot * w;
    unsigned char *a = m1 + (u64)slot * w, *b = m2 + (u64)slot * w;
    u32 *p = scratch + (u64)slot * 3 * w, *cand = p + w, *q = cand + w;
    u32 n_sup = 0, n_acs = 0, nc = 0;
    for (u32 i = 0; i < w; ++i) {
        bool on = sup[i] != 0, acs = on && i >= lo && i < hi;
        n_sup += on; n_acs += acs;
        a[i] = acs; b[i] = acs;
        if (on && !acs) cand[nc++] = i;
    }
    long long extra = __double2ll_rn(__ddiv_rn((double)n_sup, r)) - (long long)n_acs;
    if (extra <= 0) {
        st[slot] = 1;
        ach[slot] = 0.0;
        return;
    }
    st[slot] = 0;
    // pick() takes perm[..min(k, len)]: a budget above the candidates takes them all.
    u32 k1 = extra < (long long)nc ? (u32)extra : nc;
    perm(keys[2 * slot], p, nc);
    for (u32 i = 0; i < k1; ++i) a[cand[p[i]]] = 1;
    if (mode == 0) {  // independent: a second draw of the same budget
        perm(keys[2 * slot + 1], p, nc);
        for (u32 i = 0; i < k1; ++i) b[cand[p[i]]] = 1;
    } else if (mode == 1) {
        for (u32 i = 0; i < w; ++i) b[i] = a[i];
    } else if (mode == 2) {
        for (u32 i = 0; i < w; ++i) b[i] = sup[i] != 0;
    } else {  // complementary: the calibration plus the supported lines M1 lacks
        u32 nr = 0;
        for (u32 i = 0; i < w; ++i) if (sup[i] != 0 && !a[i]) q[nr++] = i;
        if (r > 2.0) {
            perm(keys[2 * slot + 1], p, nr);
            for (u32 i = 0; i < (k1 < nr ? k1 : nr); ++i) b[q[p[i]]] = 1;
        } else {
            for (u32 i = 0; i < nr; ++i) b[q[i]] = 1;
        }
    }
    for (u32 i = 0; i < w; ++i) b[i] |= sup[i] == 0;
    ach[slot] = __ddiv_rn((double)n_sup, (double)(n_acs + k1));
}

// Per item: the mean achieved R over slices in slice order, and the first failing status.
extern "C" __global__ void rp_mean(const double* ach, const int* sst, float* out, int* st,
                                   unsigned int nb, unsigned int s) {
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    double sum = 0.0;
    int code = 0;
    for (unsigned int k = 0; k < s; ++k) {
        sum = __dadd_rn(sum, ach[(u64)b * s + k]);
        if (code == 0) code = sst[(u64)b * s + k];
    }
    out[b] = (float)__ddiv_rn(sum, (double)s);
    st[b] = code;
}

// out = x * M1 and its copy `meas` (may be 0), x (B, C, H, W, S) of kind/es.
extern "C" __global__ void rp_apply(const unsigned char* x, unsigned char* out, unsigned char* meas,
                                    const unsigned char* m1, unsigned long long n,
                                    unsigned int kind, unsigned int es, unsigned int h,
                                    unsigned int w, unsigned int s, unsigned int c) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long b = e / ((unsigned long long)c * h * w * s);
    bool keep = m1[(b * s + e % s) * w + (e / s) % w] != 0;
    if (kind == 2 && es == 4) {
        float re = ((const float*)x)[2 * e], im = ((const float*)x)[2 * e + 1], k = keep ? 1.0f : 0.0f;
        float2 v = make_float2(__fsub_rn(__fmul_rn(re, k), __fmul_rn(im, 0.0f)),
                               __fadd_rn(__fmul_rn(re, 0.0f), __fmul_rn(im, k)));
        v = rt_canon(v);
        ((float2*)out)[e] = v;
        if (meas) ((float2*)meas)[e] = v;
    } else if (kind == 2) {
        double re = ((const double*)x)[2 * e], im = ((const double*)x)[2 * e + 1], k = keep ? 1.0 : 0.0;
        double2 v = make_double2(__dsub_rn(__dmul_rn(re, k), __dmul_rn(im, 0.0)),
                                 __dadd_rn(__dmul_rn(re, 0.0), __dmul_rn(im, k)));
        v = rt_canon(v);
        ((double2*)out)[e] = v;
        if (meas) ((double2*)meas)[e] = v;
    } else if (kind == 1 && es == 4) {
        float v = rt_canon(__fmul_rn(((const float*)x)[e], keep ? 1.0f : 0.0f));
        ((float*)out)[e] = v;
        if (meas) ((float*)meas)[e] = v;
    } else if (kind == 1) {
        double v = rt_canon(__dmul_rn(((const double*)x)[e], keep ? 1.0 : 0.0));
        ((double*)out)[e] = v;
        if (meas) ((double*)meas)[e] = v;
    } else if (kind >= 3) {
        unsigned short v = ((const unsigned short*)x)[e];
        if (!keep) {
            float f = kind == 3 ? h2f(v) : __uint_as_float((unsigned int)v << 16);
            float z = __fmul_rn(f, 0.0f);
            v = kind == 3 ? zero_f16(z) : (z != z ? 0x7fc0u : (unsigned short)(__float_as_uint(z) >> 16));
        }
        v = kind == 3 ? rt_canon_f16(v) : rt_canon_bf16(v);
        ((unsigned short*)out)[e] = v;
        if (meas) ((unsigned short*)meas)[e] = v;
    } else {
        for (unsigned int k = 0; k < es; ++k) {
            unsigned char v = keep ? x[e * es + k] : 0;
            out[e * es + k] = v;
            if (meas) meas[e * es + k] = v;
        }
    }
}

// mask, loss_mask and support_mask (B, 1, H, W, S) float32.
extern "C" __global__ void rp_masks(const unsigned char* m1, const unsigned char* m2,
                                    const unsigned int* flags, float* mask, float* loss,
                                    float* supm, unsigned long long n, unsigned int h,
                                    unsigned int w, unsigned int s) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long b = e / ((unsigned long long)h * w * s);
    unsigned long long k = (b * s + e % s) * w + (e / s) % w;
    mask[e] = m1[k] ? 1.0f : 0.0f;
    loss[e] = m2[k] ? 1.0f : 0.0f;
    supm[e] = flags[k] ? 1.0f : 0.0f;
}
