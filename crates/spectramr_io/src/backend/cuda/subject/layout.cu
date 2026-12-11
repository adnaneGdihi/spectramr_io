// The layout stages: SlabToChannel's permute, ComplexToReal's split, the coordinate grid and
// the acquired-extent shift. Element bytes are moved, never computed, except the narrowing.

// (B, C, X, Y, Z) -> (B, C * Z, X, Y): grid (X * Y blocks, B * C * Z rows).
template <typename T>
__device__ void ly_slab(const T* x, T* out, unsigned c, unsigned xy, unsigned z) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= xy) return;
    unsigned row = blockIdx.y, k = row % z, ci = row / z;  // ci = item * C + channel
    out[(unsigned long long)row * xy + v] = x[((unsigned long long)ci * xy + v) * z + k];
}
#define LY_SLAB(N, T)                                                                         \
    extern "C" __global__ void ly_slab##N(const T* x, T* out, unsigned c, unsigned xy,        \
                                          unsigned z) {                                       \
        ly_slab<T>(x, out, c, xy, z);                                                          \
    }
LY_SLAB(1, unsigned char)
LY_SLAB(2, unsigned short)
LY_SLAB(4, unsigned int)
LY_SLAB(8, unsigned long long)
LY_SLAB(16, ulonglong2)

// Chunks of `plane` complex values -> [re plane, im plane]; kind 0 c64, 1 c128, 2 c128 -> f32.
extern "C" __global__ void ly_c2r(const void* x, void* out, unsigned long long plane,
                                  unsigned long long n, unsigned kind) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long q = i / plane, j = i - q * plane, o = 2 * q * plane + j;
    if (kind == 0) {
        float2 v = ((const float2*)x)[i];
        ((float*)out)[o] = v.x; ((float*)out)[o + plane] = v.y;
    } else if (kind == 1) {
        double2 v = ((const double2*)x)[i];
        ((double*)out)[o] = v.x; ((double*)out)[o + plane] = v.y;
    } else {
        double2 v = ((const double2*)x)[i];
        ((float*)out)[o] = __double2float_rn(v.x); ((float*)out)[o + plane] = __double2float_rn(v.y);
    }
}

// coords (B, 3, X, Y, Z) from the axis values vals[X + Y + Z]; res (B, 3) int64.
extern "C" __global__ void ly_coords(const float* vals, float* out, long long* res, unsigned nx,
                                     unsigned ny, unsigned nz, unsigned b) {
    unsigned long long n = (unsigned long long)nx * ny * nz, i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3ull * b) res[i] = (long long)(i % 3 == 0 ? nx : (i % 3 == 1 ? ny : nz));
    if (i >= 3ull * n * b) return;
    unsigned long long q = i % (3 * n), a = q / n, p = q - a * n;
    unsigned iz = p % nz, iy = (p / nz) % ny, ix = p / ((unsigned long long)nz * ny);
    out[i] = a == 0 ? vals[ix] : (a == 1 ? vals[nx + iy] : vals[nx + ny + iz]);
}

// acquired_extent (B, m) int64 + (lx, ly, lz, 0...).
extern "C" __global__ void ly_extent(const long long* x, long long* out, unsigned m, unsigned b,
                                     long long lx, long long ly, long long lz) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * b) return;
    unsigned a = i % m;
    out[i] = x[i] + (a == 0 ? lx : (a == 1 ? ly : (a == 2 ? lz : 0)));
}
