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

// Both float64 normals of block `b` of the stream (domain 5): Box-Muller on its two u64 words,
// draw 2b = r cos, 2b + 1 = r sin (rng/stream.rs). CUDA's double log and sincos stand for the
// platform libm (both within 2 ulp), so a draw can differ from the host's in the last bits of the
// double; its float32 rounding almost never does.
__device__ void normal_f64_pair(u32 k0, u32 k1, u64 b, double* z0, double* z1) {
    u32 c[4] = {(u32)b, (u32)(b >> 32), 5u, 0u};
    philox(c, k0, k1);
    u64 a = ((u64)c[0] << 32) | c[1], e = ((u64)c[2] << 32) | c[3];
    const double t53 = 1.1102230246251565404236316680908203125e-16;
    double u1 = __dmul_rn((double)((a >> 11) + 1), t53), u2 = __dmul_rn((double)(e >> 11), t53);
    double r = __dsqrt_rn(__dmul_rn(-2.0, log(u1)));
    double sn, cn;
    sincos(__dmul_rn(6.283185307179586, u2), &sn, &cn);
    *z0 = __dmul_rn(r, cn);
    *z1 = __dmul_rn(r, sn);
}

// Draw i of the stream's float64 normal.
__device__ double normal_f64(u32 k0, u32 k1, u64 i) {
    double z0, z1;
    normal_f64_pair(k0, k1, i >> 1, &z0, &z1);
    return (i & 1) ? z1 : z0;
}
