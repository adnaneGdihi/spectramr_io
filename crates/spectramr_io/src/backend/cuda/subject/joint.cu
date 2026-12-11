// JointKSpaceImageRotation (transforms/device/joint.rs): out (B, C, H, W, D) at point (y, x) is
// the bilinear zeros-padded grid sample (torch's taps, as degrade/kernels.cu::rigid_px) of its
// plane at the rotation grid point of the rolled position ((y - dy) mod h, (x - dx) mod w).
__device__ __forceinline__ long long jr_mod(long long a, long long n) { return ((a % n) + n) % n; }
__device__ __forceinline__ float jr_ld(const float* x, unsigned long long i, unsigned q) { return x[i]; }
__device__ __forceinline__ float jr_ld(const double* x, unsigned long long i, unsigned q) { return __double2float_rn(x[i]); }
__device__ __forceinline__ float jr_ld(const float2* x, unsigned long long i, unsigned q) { return q ? x[i].y : x[i].x; }
__device__ __forceinline__ float jr_ld(const double2* x, unsigned long long i, unsigned q) { return __double2float_rn(q ? x[i].y : x[i].x); }
__device__ __forceinline__ void jr_st(float* y, unsigned long long i, unsigned q, float v) { y[i] = v; }
__device__ __forceinline__ void jr_st(double* y, unsigned long long i, unsigned q, float v) { y[i] = (double)v; }
__device__ __forceinline__ void jr_st(float2* y, unsigned long long i, unsigned q, float v) { if (q) y[i].y = v; else y[i].x = v; }
__device__ __forceinline__ void jr_st(double2* y, unsigned long long i, unsigned q, float v) { if (q) y[i].y = v; else y[i].x = v; }

template <typename X>
__device__ void jr_rot(const X* x, X* y, const float* cs, const int* sh, const float* ax,
                       unsigned c, unsigned h, unsigned w, unsigned d, unsigned comps,
                       unsigned long long n) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned q = (unsigned)(e % comps);
    unsigned long long el = e / comps;
    unsigned dd = (unsigned)(el % d);
    unsigned xo = (unsigned)(el / d % w), yo = (unsigned)(el / d / w % h);
    unsigned long long p = el / d / w / h;
    unsigned b = (unsigned)(p / c);
    unsigned yy = (unsigned)jr_mod((long long)yo - sh[2 * b], h);
    unsigned xx = (unsigned)jr_mod((long long)xo - sh[2 * b + 1], w);
    const float *bx = ax, *by = ax + w;
    float co = cs[2 * b], si = cs[2 * b + 1];
    float gx = __fadd_rn(__fmul_rn(bx[xx], co), __fmul_rn(by[yy], -si));
    float gy = __fadd_rn(__fmul_rn(bx[xx], si), __fmul_rn(by[yy], co));
    float fx = __fmaf_rn(__fadd_rn(gx, 1.0f), (float)w / 2.0f, -0.5f);
    float fy = __fmaf_rn(__fadd_rn(gy, 1.0f), (float)h / 2.0f, -0.5f);
    float xw = floorf(fx), yn = floorf(fy);
    float we = __fsub_rn(fx, xw), ns = __fsub_rn(fy, yn);
    unsigned long long out = el;
    if (isnan(we) || isnan(ns)) {
        jr_st(y, out, q, isnan(we) ? we : ns);
        return;
    }
    float ea = __fsub_rn(1.0f, we), so = __fsub_rn(1.0f, ns);
    long long ixw = (long long)xw, iyn = (long long)yn;
    bool vw = ixw >= 0 && ixw < w, ve = ixw + 1 >= 0 && ixw + 1 < w;
    bool vn = iyn >= 0 && iyn < h, vs = iyn + 1 >= 0 && iyn + 1 < h;
    float w0 = __fmul_rn(so, ea), w1 = __fmul_rn(so, we), w2 = __fmul_rn(ns, ea), w3 = __fmul_rn(ns, we);
#define JR_AT(r, cc) ((((p * h + (unsigned long long)(r)) * w + (unsigned long long)(cc)) * d) + dd)
    float t0 = vw && vn ? jr_ld(x, JR_AT(iyn, ixw), q) : 0.0f;
    float t1 = ve && vn ? jr_ld(x, JR_AT(iyn, ixw + 1), q) : 0.0f;
    float t2 = vw && vs ? jr_ld(x, JR_AT(iyn + 1, ixw), q) : 0.0f;
    float t3 = ve && vs ? jr_ld(x, JR_AT(iyn + 1, ixw + 1), q) : 0.0f;
#undef JR_AT
    float v = __fmaf_rn(t1, w1, __fmul_rn(t0, w0));
    v = __fmaf_rn(t3, w3, __fmaf_rn(t2, w2, v));
    jr_st(y, out, q, v);
}
#define JR(TAG, X)                                                                               \
    extern "C" __global__ void jr_rot_##TAG(const X* x, X* y, const float* cs, const int* sh,   \
                                            const float* ax, unsigned c, unsigned h, unsigned w, \
                                            unsigned d, unsigned comps, unsigned long long n) {  \
        jr_rot<X>(x, y, cs, sh, ax, c, h, w, d, comps, n);                                       \
    }
JR(f4, float)
JR(f8, double)
JR(c8, float2)
JR(c16, double2)
