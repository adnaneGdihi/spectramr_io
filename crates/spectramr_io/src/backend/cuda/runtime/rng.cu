// Device draws shared by the NVRTC modules (prepended to each source): Philox4x32-10 and the
// stream's normals at the host's counters (rng/stream.rs, rng/normal.rs), bitwise for float32.
typedef unsigned int u32;
typedef unsigned long long u64;

// Philox4x32-10 (kernels/philox.rs).
__device__ __forceinline__ void philox(u32 c[4], u32 k0, u32 k1) {
    for (int r = 0; r < 10; ++r) {
        if (r > 0) { k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
        u32 hi0 = __umulhi(0xD2511F53u, c[0]), lo0 = 0xD2511F53u * c[0];
        u32 hi1 = __umulhi(0xCD9E8D57u, c[2]), lo1 = 0xCD9E8D57u * c[2];
        u32 n0 = hi1 ^ c[1] ^ k0, n2 = hi0 ^ c[3] ^ k1;
        c[0] = n0; c[1] = lo1; c[2] = n2; c[3] = lo0;
    }
}

// rng/normal.rs: Cephes logf on (0, 1], unfused.
__device__ __forceinline__ float cephes_ln(float x) {
    u32 bits = __float_as_uint(x);
    float m = __uint_as_float((bits & 0x007fffffu) | 0x3f000000u);
    bool small = m < 0.70710678118654752440f;
    float e = (float)((int)(bits >> 23) - 126 - (small ? 1 : 0));
    float v = small ? __fsub_rn(__fadd_rn(m, m), 1.0f) : __fsub_rn(m, 1.0f);
    float z = __fmul_rn(v, v);
    float y = __fsub_rn(__fmul_rn(7.0376836e-2f, v), 1.151461e-1f);
    const float cs[7] = {1.1676999e-1f, -1.2420141e-1f, 1.4249323e-1f, -1.6668058e-1f,
                         2.0000714e-1f, -2.4999994e-1f, 3.333333e-1f};
    for (int k = 0; k < 7; ++k) y = __fadd_rn(__fmul_rn(y, v), cs[k]);
    y = __fmul_rn(__fmul_rn(y, v), z);
    y = __fadd_rn(y, __fmul_rn(-2.1219444e-4f, e));
    y = __fadd_rn(y, __fmul_rn(-0.5f, z));
    return __fadd_rn(__fadd_rn(v, y), __fmul_rn(0.6933594f, e));
}

// rng/normal.rs: (sin, cos) of 2 pi u.
__device__ __forceinline__ void sincos_turns(float u, float* so, float* co) {
    int q = __float2int_rz(__fadd_rn(__fmul_rn(u, 4.0f), 0.5f));
    float x = __fmul_rn(__fsub_rn(u, __fmul_rn((float)q, 0.25f)), 6.28318530717958647692f);
    float z = __fmul_rn(x, x);
    float ps = __fsub_rn(__fmul_rn(__fadd_rn(__fmul_rn(-1.9515296e-4f, z), 8.332161e-3f), z), 1.6666655e-1f);
    float s = __fadd_rn(x, __fmul_rn(__fmul_rn(x, z), ps));
    float pc = __fadd_rn(__fmul_rn(__fsub_rn(__fmul_rn(2.4433157e-5f, z), 1.3887316e-3f), z), 4.1666646e-2f);
    float c = __fadd_rn(__fsub_rn(1.0f, __fmul_rn(0.5f, z)), __fmul_rn(__fmul_rn(z, z), pc));
    if (q & 1) { float t = s; s = c; c = -t; }
    if (q & 2) { s = -s; c = -c; }
    *so = s; *co = c;
}

// Draw i of the stream's float32 uniform (domain 3): the word's top 24 bits times 2^-24.
__device__ __forceinline__ float uniform_f32(u32 k0, u32 k1, u64 i) {
    u64 b = i >> 2;
    u32 c[4] = {(u32)b, (u32)(b >> 32), 3u, 0u};
    philox(c, k0, k1);
    return __fmul_rn((float)(c[i & 3] >> 8), 5.9604644775390625e-8f);
}

// Draw i of the stream's float32 normal (domain 9): block i / 4, pair (i % 4) / 2.
__device__ float normal_f32(u32 k0, u32 k1, u64 i) {
    u64 b = i >> 2;
    u32 lane = (u32)(i & 3), p = lane >> 1;
    u32 c[4] = {(u32)b, (u32)(b >> 32), 9u, 0u};
    philox(c, k0, k1);
    const float sc = 5.9604644775390625e-8f;
    float u1 = __fmul_rn((float)(int)((c[2 * p] >> 8) + 1), sc);
    float u2 = __fmul_rn((float)(int)(c[2 * p + 1] >> 8), sc);
    float r = __fsqrt_rn(__fmul_rn(-2.0f, cephes_ln(u1)));
    float s, co;
    sincos_turns(u2, &s, &co);
    return (lane & 1) ? __fmul_rn(r, s) : __fmul_rn(r, co);
}

// The float64 normal of rng/normal64.rs (fdlibm's log, __sin, __cos and the three-stage pi/2
// reduction), every operation an explicit-rounding intrinsic so no module's --fmad setting
// contracts it: the draws are bitwise the host's.
#define DM __dmul_rn
#define DA __dadd_rn
#define DS __dsub_rn

__device__ __forceinline__ double fd_log(double x) {
    const double ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10;
    const double lg0 = 6.666666666666735130e-01, lg1 = 3.999999999940941908e-01,
                 lg2 = 2.857142874366239149e-01, lg3 = 2.222219843214978396e-01,
                 lg4 = 1.818357216161805012e-01, lg5 = 1.531383769920937332e-01,
                 lg6 = 1.479819860511658591e-01;
    u64 bits = (u64)__double_as_longlong(x);
    u32 hx = (u32)(bits >> 32) + (0x3ff00000u - 0x3fe6a09eu);
    int k = (int)(hx >> 20) - 0x3ff;
    hx = (hx & 0x000fffffu) + 0x3fe6a09eu;
    double m = __longlong_as_double((long long)(((u64)hx << 32) | (bits & 0xffffffffull)));
    double f = DS(m, 1.0);
    double hfsq = DM(DM(0.5, f), f);
    double s = __ddiv_rn(f, DA(2.0, f));
    double z = DM(s, s), w = DM(z, z);
    double t1 = DM(w, DA(lg1, DM(w, DA(lg3, DM(w, lg5)))));
    double t2 = DM(z, DA(lg0, DM(w, DA(lg2, DM(w, DA(lg4, DM(w, lg6)))))));
    double dk = (double)k;
    double v = DA(DM(s, DA(hfsq, DA(t2, t1))), DM(dk, ln2_lo));
    return DA(DA(DS(v, hfsq), f), DM(dk, ln2_hi));
}

__device__ __forceinline__ double fd_ksin(double x, double y) {
    const double s0 = -1.66666666666666324348e-01, s1 = 8.33333333332248946124e-03,
                 s2 = -1.98412698298579493134e-04, s3 = 2.75573137070700676789e-06,
                 s4 = -2.50507602534068634195e-08, s5 = 1.58969099521155010221e-10;
    double z = DM(x, x), w = DM(z, z);
    double r = DA(DA(s1, DM(z, DA(s2, DM(z, s3)))), DM(DM(z, w), DA(s4, DM(z, s5))));
    double v = DM(z, x);
    return DS(x, DS(DS(DM(z, DS(DM(0.5, y), DM(v, r))), y), DM(v, s0)));
}

__device__ __forceinline__ double fd_kcos(double x, double y) {
    const double c0 = 4.16666666666666019037e-02, c1 = -1.38888888888741095749e-03,
                 c2 = 2.48015872894767294178e-05, c3 = -2.75573143513906633035e-07,
                 c4 = 2.08757232129817482790e-09, c5 = -1.13596475577881948265e-11;
    double z = DM(x, x), w = DM(z, z);
    double r = DA(DM(z, DA(c0, DM(z, DA(c1, DM(z, c2))))),
                  DM(DM(w, w), DA(c3, DM(z, DA(c4, DM(z, c5))))));
    double hz = DM(0.5, z), w2 = DS(1.0, hz);
    return DA(w2, DA(DS(DS(1.0, w2), hz), DS(DM(z, r), DM(x, y))));
}

// (sin x, cos x) for x in [0, 2 pi).
__device__ __forceinline__ void fd_sincos(double x, double* so, double* co) {
    const double toint = 6755399441055744.0, invpio2 = 6.36619772367581382433e-01;
    const double p1 = 1.57079632673412561417e+00, p2 = 6.07710050630396597660e-11;
    const double p3 = 2.02226624871116645580e-21, p3t = 8.47842766036889956997e-32;
    double fnn = DS(DA(DM(x, invpio2), toint), toint);
    int n = (int)fnn;
    double r = DS(x, DM(fnn, p1));
    double t = r, w = DM(fnn, p2);
    r = DS(t, w);
    t = r;
    w = DM(fnn, p3);
    r = DS(t, w);
    w = DS(DM(fnn, p3t), DS(DS(t, r), w));
    double y0 = DS(r, w), y1 = DS(DS(r, y0), w);
    double s = fd_ksin(y0, y1), c = fd_kcos(y0, y1);
    if (n & 1) { double q = s; s = c; c = -q; }
    if (n & 2) { s = -s; c = -c; }
    *so = s; *co = c;
}

// Both float64 normals of block `b` of the stream (domain 5): draw 2b = r cos, 2b + 1 = r sin.
__device__ void normal_f64_pair(u32 k0, u32 k1, u64 b, double* z0, double* z1) {
    u32 c[4] = {(u32)b, (u32)(b >> 32), 5u, 0u};
    philox(c, k0, k1);
    u64 a = ((u64)c[0] << 32) | c[1], e = ((u64)c[2] << 32) | c[3];
    const double t53 = 1.1102230246251565404236316680908203125e-16;
    double u1 = DM((double)((a >> 11) + 1), t53), u2 = DM((double)(e >> 11), t53);
    double r = __dsqrt_rn(DM(-2.0, fd_log(u1)));
    double sn, cn;
    fd_sincos(DM(6.283185307179586, u2), &sn, &cn);
    *z0 = DM(r, cn);
    *z1 = DM(r, sn);
}

// Draw i of the stream's float64 normal.
__device__ double normal_f64(u32 k0, u32 k1, u64 i) {
    double z0, z1;
    normal_f64_pair(k0, k1, i >> 1, &z0, &z1);
    return (i & 1) ? z1 : z0;
}

// ---- Variable-word draws (rng/draw.rs): draw `index` of a kind reads the u64s of blocks
// [index_lo, index_hi, domain, j], j = 0, 1, ..., two per block, high word first. ----
#define D_BELOW 6u
#define D_PERM 7u
#define D_WEIGHTED 8u

// Word `s` of the sub-stream (domain, index) of the stream keyed by `seed`.
__device__ __forceinline__ u64 draw_word(u64 seed, u32 domain, u64 index, u64 s) {
    u32 c[4] = {(u32)index, (u32)(index >> 32), domain, (u32)(s >> 1)};
    philox(c, (u32)seed, (u32)(seed >> 32));
    u32 l = (u32)(s & 1);
    return ((u64)c[2 * l] << 32) | c[2 * l + 1];
}

// Sub::next_u64 in order, one block of two words at a time.
struct Sub {
    u64 seed, index;
    u32 domain, j, lane, w[4];
    __device__ Sub(u64 s, u32 d, u64 i) : seed(s), index(i), domain(d), j(0), lane(2) {}
    __device__ u64 next() {
        if (lane == 2) {
            u32 c[4] = {(u32)index, (u32)(index >> 32), domain, j++};
            philox(c, (u32)seed, (u32)(seed >> 32));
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

// Stream::permutation_into: Fisher-Yates from the last position down, j = below(t + 1).
__device__ void draw_perm(u64 seed, u64 index, u32* p, u32 n) {
    for (u32 t = 0; t < n; ++t) p[t] = t;
    Sub s(seed, D_PERM, index);
    for (u32 t = n > 0 ? n - 1 : 0; t >= 1; --t) {
        u32 j = (u32)s.below((u64)t + 1);
        u32 v = p[t]; p[t] = p[j]; p[j] = v;
    }
}

// Stream::fill_below, draw `index`: uniform in [0, n), n >= 1, on 64 bits.
__device__ u64 draw_below(u64 seed, u64 index, u64 n) {
    Sub s(seed, D_BELOW, index);
    return s.below(n);
}

// weighted_key (rng/draw.rs): item m of sample `index` has e_m = -ln(u_m) / w_m, u_m the m-th
// word mapped to (0, 1]. A zero weight is never taken: +inf.
__device__ double draw_weighted_key(u64 seed, u64 index, u64 m, double w) {
    if (!(w > 0.0)) return __longlong_as_double(0x7ff0000000000000ll);
    double u = DM((double)((draw_word(seed, D_WEIGHTED, index, m) >> 11) + 1),
                  1.1102230246251565404236316680908203125e-16);
    return __ddiv_rn(-fd_log(u), w);
}
