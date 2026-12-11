// Crop / Pad / CropOrPad / CentredFit: one gather through per-item maps of the three spatial
// axes and, when cmap is set, of the channel axis (negative: the item's fill, 16 bytes each).
// grid (output voxel blocks, items * output channels).
template <typename T>
__device__ void cp_gather(const T* x, T* out, const int* maps, const int* cmap, const T* fill,
                          unsigned c,
                          unsigned nx, unsigned ny, unsigned nz, unsigned oc, unsigned ox,
                          unsigned oy, unsigned oz) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x, ovox = ox * oy * oz;
    if (v >= ovox) return;
    unsigned row = blockIdx.y, item = row / oc, co = row - item * oc;
    unsigned iz = v % oz, t = v / oz, iy = t % oy, ix = t / oy;
    const int* m = maps + (unsigned long long)item * (ox + oy + oz);
    int sc = cmap ? cmap[row] : (int)co, sx = m[ix], sy = m[ox + iy], sz = m[ox + oy + iz];
    T val;
    if (sc < 0 || sx < 0 || sy < 0 || sz < 0) {
        val = *(const T*)((const char*)fill + 16ull * item);
    } else {
        unsigned long long src = (unsigned long long)item * c + sc;
        val = x[(src * nx + sx) * ny * nz + (unsigned long long)sy * nz + sz];
    }
    out[(unsigned long long)row * ovox + v] = val;
}

// The same gather with one x row per block (grid (yz blocks, items * output channels * ox)):
// the channel and x maps are read once per block and the voxel index costs one division.
template <typename T>
__device__ void cp_gather_x(const T* x, T* out, const int* maps, const int* cmap, const T* fill,
                            unsigned c, unsigned nx, unsigned ny, unsigned nz, unsigned oc,
                            unsigned ox, unsigned oy, unsigned oz) {
    unsigned v = blockIdx.x * blockDim.x + threadIdx.x, oyz = oy * oz;
    if (v >= oyz) return;
    unsigned rx = blockIdx.y, row = rx / ox, ix = rx - row * ox, item = row / oc;
    unsigned co = row - item * oc, iy = v / oz, iz = v - iy * oz;
    const int* m = maps + (unsigned long long)item * (ox + oy + oz);
    int sc = cmap ? cmap[row] : (int)co, sx = m[ix], sy = m[ox + iy], sz = m[ox + oy + iz];
    T val;
    if (sc < 0 || sx < 0 || sy < 0 || sz < 0) {
        val = *(const T*)((const char*)fill + 16ull * item);
    } else {
        unsigned long long src = (unsigned long long)item * c + sc;
        val = x[(src * nx + sx) * ny * nz + (unsigned long long)sy * nz + sz];
    }
    out[(unsigned long long)rx * oyz + v] = val;
}

#define CP_GATHER(N, T)                                                                         \
    extern "C" __global__ void cp_gather##N(const T* x, T* out, const int* maps,               \
                                            const int* cmap, const T* fill, unsigned c,         \
                                            unsigned nx, unsigned ny, unsigned nz,  \
                                            unsigned oc, unsigned ox, unsigned oy,              \
                                            unsigned oz) {                                      \
        cp_gather<T>(x, out, maps, cmap, fill, c, nx, ny, nz, oc, ox, oy, oz);                         \
    }                                                                                           \
    extern "C" __global__ void cp_gather_x##N(const T* x, T* out, const int* maps,             \
                                              const int* cmap, const T* fill, unsigned c,       \
                                              unsigned nx, unsigned ny, unsigned nz,            \
                                              unsigned oc, unsigned ox, unsigned oy,            \
                                              unsigned oz) {                                    \
        cp_gather_x<T>(x, out, maps, cmap, fill, c, nx, ny, nz, oc, ox, oy, oz);              \
    }
CP_GATHER(1, unsigned char)
CP_GATHER(2, unsigned short)
CP_GATHER(4, unsigned int)
CP_GATHER(8, unsigned long long)
CP_GATHER(16, ulonglong2)

// The maximum (stat 1) / minimum (2) fill of each item under the host's extremum rule: the
// first NaN wins, otherwise the first element equal to the extreme (so -0 and +0 tie by
// position). st per item: [extreme key, first NaN index, first extreme index]. Elements are
// raw bits U of N bytes; FL marks a float, SG a signed integer.
typedef unsigned long long u64x;
#define CP_NONE 0xffffffffffffffffull

template <typename U, int FL, int SG>
__device__ __forceinline__ bool cp_nan(U b) {
    if (!FL) return false;
    const int n = 8 * sizeof(U);
    const int mb = n == 16 ? 10 : (n == 32 ? 23 : 52);
    u64x v = (u64x)b, mant = (1ull << mb) - 1, ex = ((n == 64 ? ~0ull : (1ull << n) - 1) >> 1) & ~mant;
    return (v & ex) == ex && (v & mant) != 0;
}

template <typename U, int FL, int SG>
__device__ __forceinline__ u64x cp_key(U b) {
    const int n = 8 * sizeof(U);
    u64x v = (u64x)b, sign = 1ull << (n - 1);
    if (FL) {
        if ((v & (sign - 1)) == 0) v = 0;  // -0 keys as +0
        return (v & sign) ? (~v & (n == 64 ? ~0ull : (1ull << n) - 1)) : (v | sign);
    }
    return SG ? (v ^ sign) : v;
}

__device__ __forceinline__ u64x cp_wmin(u64x v) {
    for (int o = 16; o; o >>= 1) { u64x w = __shfl_down_sync(0xffffffffu, v, o); v = w < v ? w : v; }
    return v;
}
__device__ __forceinline__ u64x cp_wmax(u64x v) {
    for (int o = 16; o; o >>= 1) { u64x w = __shfl_down_sync(0xffffffffu, v, o); v = w > v ? w : v; }
    return v;
}

extern "C" __global__ void cp_xinit(u64x* st, unsigned b, unsigned stat) {
    unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= b) return;
    st[3 * k] = stat == 1 ? 0ull : CP_NONE;
    st[3 * k + 1] = CP_NONE;
    st[3 * k + 2] = CP_NONE;
}

// grid (blocks, items): pass 1 the extreme key and the first NaN.
template <typename U, int FL, int SG>
__device__ void cp_xpass1(const U* x, u64x per, u64x* st, unsigned stat) {
    const U* s = x + (u64x)blockIdx.y * per;
    u64x ext = stat == 1 ? 0ull : CP_NONE, nan = CP_NONE;
    for (u64x i = (u64x)blockIdx.x * blockDim.x + threadIdx.x; i < per; i += (u64x)gridDim.x * blockDim.x) {
        U b = s[i];
        if (cp_nan<U, FL, SG>(b)) { if (i < nan) nan = i; continue; }
        u64x k = cp_key<U, FL, SG>(b);
        ext = stat == 1 ? (k > ext ? k : ext) : (k < ext ? k : ext);
    }
    ext = stat == 1 ? cp_wmax(ext) : cp_wmin(ext);
    nan = cp_wmin(nan);
    if ((threadIdx.x & 31) == 0) {
        u64x* t = st + 3 * blockIdx.y;
        if (stat == 1) atomicMax(t, ext); else atomicMin(t, ext);
        if (nan != CP_NONE) atomicMin(t + 1, nan);
    }
}

// pass 2: the first index whose key is the extreme (skipped when a NaN won).
template <typename U, int FL, int SG>
__device__ void cp_xpass2(const U* x, u64x per, u64x* st) {
    const U* s = x + (u64x)blockIdx.y * per;
    u64x* t = st + 3 * blockIdx.y;
    if (t[1] != CP_NONE) return;
    u64x want = t[0], first = CP_NONE;
    for (u64x i = (u64x)blockIdx.x * blockDim.x + threadIdx.x; i < per; i += (u64x)gridDim.x * blockDim.x) {
        U b = s[i];
        if (!cp_nan<U, FL, SG>(b) && cp_key<U, FL, SG>(b) == want && i < first) first = i;
    }
    first = cp_wmin(first);
    if ((threadIdx.x & 31) == 0 && first != CP_NONE) atomicMin(t + 2, first);
}

// The fill bytes of each item: the winning element itself.
template <typename U>
__device__ void cp_xfill(const U* x, u64x per, const u64x* st, unsigned b, unsigned char* fill) {
    unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= b) return;
    const u64x* t = st + 3 * k;
    u64x i = t[1] != CP_NONE ? t[1] : t[2];
    *(U*)(fill + 16ull * k) = x[(u64x)k * per + i];
}

#define CP_STAT(TAG, U, FL, SG)                                                                  \
    extern "C" __global__ void cp_x1_##TAG(const U* x, u64x per, u64x* st, unsigned stat) {      \
        cp_xpass1<U, FL, SG>(x, per, st, stat);                                                  \
    }                                                                                            \
    extern "C" __global__ void cp_x2_##TAG(const U* x, u64x per, u64x* st) {                     \
        cp_xpass2<U, FL, SG>(x, per, st);                                                        \
    }                                                                                            \
    extern "C" __global__ void cp_xf_##TAG(const U* x, u64x per, const u64x* st, unsigned b,     \
                                           unsigned char* fill) {                                \
        cp_xfill<U>(x, per, st, b, fill);                                                        \
    }
CP_STAT(u1, unsigned char, 0, 0)
CP_STAT(i1, unsigned char, 0, 1)
CP_STAT(i2, unsigned short, 0, 1)
CP_STAT(f2, unsigned short, 1, 0)
CP_STAT(i4, unsigned int, 0, 1)
CP_STAT(f4, unsigned int, 1, 0)
CP_STAT(i8, unsigned long long, 0, 1)
CP_STAT(f8, unsigned long long, 1, 0)
