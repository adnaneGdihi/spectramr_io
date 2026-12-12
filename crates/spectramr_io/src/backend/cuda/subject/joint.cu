// JointKSpaceImageRotation (transforms/device/joint.rs): out (B, C, H, W, D) at point (y, x) is
// the bilinear grid sample (runtime/grid_tap.cu) of its plane at the rotation grid point of the
// rolled position ((y - dy) mod h, (x - dx) mod w).
__device__ __forceinline__ long long jr_mod(long long a, long long n) { return ((a % n) + n) % n; }
__device__ __forceinline__ float jr_ld(const float* x, unsigned long long i, unsigned q) { return x[i]; }
__device__ __forceinline__ float jr_ld(const double* x, unsigned long long i, unsigned q) { return __double2float_rn(x[i]); }
__device__ __forceinline__ float jr_ld(const float2* x, unsigned long long i, unsigned q) { return q ? x[i].y : x[i].x; }
__device__ __forceinline__ float jr_ld(const double2* x, unsigned long long i, unsigned q) { return __double2float_rn(q ? x[i].y : x[i].x); }
__device__ __forceinline__ void jr_st(float* y, unsigned long long i, unsigned q, float v) { y[i] = rt_canon(v); }
__device__ __forceinline__ void jr_st(double* y, unsigned long long i, unsigned q, float v) { y[i] = rt_canon((double)v); }
__device__ __forceinline__ void jr_st(float2* y, unsigned long long i, unsigned q, float v) { if (q) y[i].y = rt_canon(v); else y[i].x = rt_canon(v); }
__device__ __forceinline__ void jr_st(double2* y, unsigned long long i, unsigned q, float v) { if (q) y[i].y = rt_canon((double)v); else y[i].x = rt_canon((double)v); }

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
    GtTaps t = gt_taps(ax[xx], ax[w + yy], cs[2 * b], cs[2 * b + 1], h, w);
    unsigned long long out = el;
    if (t.nan) {
        jr_st(y, out, q, t.nanv);
        return;
    }
#define JR_AT(r, cc) ((((p * h + (unsigned long long)(r)) * w + (unsigned long long)(cc)) * d) + dd)
    float t0 = t.v[0] ? jr_ld(x, JR_AT(t.iy, t.ix), q) : 0.0f;
    float t1 = t.v[1] ? jr_ld(x, JR_AT(t.iy, t.ix + 1), q) : 0.0f;
    float t2 = t.v[2] ? jr_ld(x, JR_AT(t.iy + 1, t.ix), q) : 0.0f;
    float t3 = t.v[3] ? jr_ld(x, JR_AT(t.iy + 1, t.ix + 1), q) : 0.0f;
#undef JR_AT
    float v = gt_mix(t, t0, t1, t2, t3);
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
