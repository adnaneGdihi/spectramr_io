// RepetitionRegister (transforms/device/rep_shift.rs): grid (values of one item, items); each
// complex value times its slab's ramp exp(-2 pi i (fy dy + fx dx)) on centred frequencies, the
// phase in float64 (shift_kspace) or float32 (fourier_shift's ramp), every op rounded on its own;
// a NaN shift copies the value, as the host's zero shift leaves it untouched.
template <typename T>
__device__ __forceinline__ T rs_mul(T a, T b);
template <> __device__ __forceinline__ float rs_mul(float a, float b) { return __fmul_rn(a, b); }
template <> __device__ __forceinline__ double rs_mul(double a, double b) { return __dmul_rn(a, b); }
template <typename T>
__device__ __forceinline__ T rs_add(T a, T b);
template <> __device__ __forceinline__ float rs_add(float a, float b) { return __fadd_rn(a, b); }
template <> __device__ __forceinline__ double rs_add(double a, double b) { return __dadd_rn(a, b); }
template <typename T>
__device__ __forceinline__ T rs_sub(T a, T b);
template <> __device__ __forceinline__ float rs_sub(float a, float b) { return __fsub_rn(a, b); }
template <> __device__ __forceinline__ double rs_sub(double a, double b) { return __dsub_rn(a, b); }

template <typename T>
__device__ void rs_ramp(const T* x, T* out, const double* tab, unsigned slabs,
                        unsigned long long slab, unsigned h, unsigned w, unsigned ramp64) {
    unsigned long long e = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long per = (unsigned long long)slabs * slab;
    if (e >= per) return;
    unsigned b = blockIdx.y;
    unsigned long long at = (unsigned long long)b * per + e;
    unsigned s = (unsigned)(e / slab);
    const double* d = tab + 2 * ((unsigned long long)b * slabs + s);
    T re = x[2 * at], im = x[2 * at + 1];
    double dy = d[0], dx = d[1];
    if (!(dy != dy) && !(dy == 0.0 && dx == 0.0)) {
        unsigned long long hw = (unsigned long long)h * w, pix = e % hw;
        unsigned y = (unsigned)(pix / w), xi = (unsigned)(pix % w);
        T cr, ci;
        if (ramp64) {
            double fy = __ddiv_rn(__dsub_rn((double)y, (double)(h / 2)), (double)h);
            double fx = __ddiv_rn(__dsub_rn((double)xi, (double)(w / 2)), (double)w);
            double phi = __dmul_rn(-2.0 * 3.141592653589793,
                                   __dadd_rn(__dmul_rn(fy, dy), __dmul_rn(fx, dx)));
            cr = (T)cos(phi);
            ci = (T)sin(phi);
        } else {
            float fy = __fdiv_rn(__fsub_rn((float)y, (float)(h / 2)), (float)h);
            float fx = __fdiv_rn(__fsub_rn((float)xi, (float)(w / 2)), (float)w);
            float phi = __fmul_rn((float)(-2.0 * 3.141592653589793),
                                  __fadd_rn(__fadd_rn(0.0f, __fmul_rn(fy, (float)dy)),
                                            __fmul_rn(fx, (float)dx)));
            cr = (T)(float)cos((double)phi);
            ci = (T)(float)sin((double)phi);
        }
        T nr = rs_sub(rs_mul(re, cr), rs_mul(im, ci));
        T ni = rs_add(rs_mul(re, ci), rs_mul(im, cr));
        re = nr;
        im = ni;
    }
    out[2 * at] = rt_canon(re);
    out[2 * at + 1] = rt_canon(im);
}

#define RS(TAG, T)                                                                              \
    extern "C" __global__ void rs_ramp_##TAG(const T* x, T* out, const double* tab,             \
                                             unsigned slabs, unsigned long long slab, unsigned h, \
                                             unsigned w, unsigned ramp64) {                          \
        rs_ramp<T>(x, out, tab, slabs, slab, h, w, ramp64);                                     \
    }
RS(f, float)
RS(d, double)
