// RefuseSpatialAugmentationOfPaddedSlice: one status per item, its acquired_extent (B, 6)
// against the grid.
extern "C" __global__ void hd_extent(const long long* e, int* status, unsigned b, long long gx,
                                     long long gy, long long gz) {
    unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= b) return;
    const long long* v = e + 6ull * k;
    bool ok = v[0] == 0 && v[1] == 0 && v[2] == 0 && v[3] == gx && v[4] == gy && v[5] == gz;
    status[k] = ok ? 0 : 1;
}

// PhaseResidualTransform (transforms/project/phase_residual.rs): pass 1 writes per voxel
// (re, im, ur, ui) in float64, pass 2 the wrapped residual from the k x k box of the phasors,
// in the host's order (x offset outer, y inner), every operation IEEE-rounded on its own.
template <typename S>
__device__ void pr_unit(const S* x, double* w, unsigned long long n, unsigned cc, unsigned long long vox,
                        unsigned pairs, unsigned complex_in) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long v = i % vox, bc = i / vox, c = bc % cc, b = bc / cc;
    double re, im;
    if (complex_in) {
        re = (double)x[2 * i];
        im = (double)x[2 * i + 1];
    } else if (pairs == 1) {
        unsigned long long base = b * 2ull * cc * vox;
        re = (double)x[base + c * vox + v];
        im = (double)x[base + (c + cc) * vox + v];
    } else {
        re = (double)x[i];
        im = 0.0;
    }
    double m = __dsqrt_rn(__dadd_rn(__dmul_rn(re, re), __dmul_rn(im, im)));
    double ur = 1.0, ui = 0.0;
    if (!(m == 0.0)) {
        ur = __ddiv_rn(re, m);
        ui = __ddiv_rn(im, m);
    }
    double* o = w + 4 * i;
    o[0] = re;
    o[1] = im;
    o[2] = ur;
    o[3] = ui;
}

template <typename T> __device__ __forceinline__ T pr_round(double v);
template <> __device__ __forceinline__ float pr_round<float>(double v) { return __double2float_rn(v); }
template <> __device__ __forceinline__ double pr_round<double>(double v) { return v; }

template <typename T>
__device__ void pr_res(const double* w, T* out, unsigned long long n, unsigned nx, unsigned ny,
                       unsigned nz, int p) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned z = (unsigned)(i % nz);
    unsigned long long t = i / nz;
    unsigned y = (unsigned)(t % ny);
    t /= ny;
    unsigned x = (unsigned)(t % nx);
    unsigned long long plane = t / nx;
    double sr = 0.0, si = 0.0;
    for (int dx = -p; dx <= p; ++dx) {
        int xx = (int)x + dx;
        if (xx < 0 || xx >= (int)nx) continue;
        for (int dy = -p; dy <= p; ++dy) {
            int yy = (int)y + dy;
            if (yy < 0 || yy >= (int)ny) continue;
            const double* u = w + 4 * (((plane * nx + xx) * ny + yy) * nz + z);
            sr = __dadd_rn(sr, u[2]);
            si = __dadd_rn(si, u[3]);
        }
    }
    const double* a = w + 4 * i;
    const double PI = 3.141592653589793, TWO_PI = 6.283185307179586;
    double d = __dadd_rn(atan2(a[1], a[0]), -atan2(si, sr));
    if (d > PI) d = __dadd_rn(d, -TWO_PI);
    else if (d <= -PI) d = __dadd_rn(d, TWO_PI);
    out[i] = rt_canon(pr_round<T>(d));
}

extern "C" __global__ void pr_unit_f(const float* x, double* w, unsigned long long n, unsigned cc,
                                     unsigned long long vox, unsigned pairs, unsigned cplx) {
    pr_unit<float>(x, w, n, cc, vox, pairs, cplx);
}
extern "C" __global__ void pr_unit_d(const double* x, double* w, unsigned long long n, unsigned cc,
                                     unsigned long long vox, unsigned pairs, unsigned cplx) {
    pr_unit<double>(x, w, n, cc, vox, pairs, cplx);
}
extern "C" __global__ void pr_res_f(const double* w, float* out, unsigned long long n, unsigned nx,
                                    unsigned ny, unsigned nz, int p) {
    pr_res<float>(w, out, n, nx, ny, nz, p);
}
extern "C" __global__ void pr_res_d(const double* w, double* out, unsigned long long n,
                                    unsigned nx, unsigned ny, unsigned nz, int p) {
    pr_res<double>(w, out, n, nx, ny, nz, p);
}
