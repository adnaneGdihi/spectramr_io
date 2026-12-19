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
