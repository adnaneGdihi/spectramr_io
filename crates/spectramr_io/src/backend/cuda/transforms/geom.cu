
// ---- Geometry (transforms/cuda/geom.rs): Flip as one gather per element ----
// flags per item: bit a set flips spatial axis a (stage/flip.rs flipped).
// grid (plane blocks of 1024, rows * nx): each thread moves 4 elements of one (row, x) plane.
extern "C" __global__ void gm_flip(const float* x, float* out, const u32* flags, u32 c, u32 nx,
                                   u32 ny, u32 nz) {
    u32 plane = ny * nz, ra = blockIdx.y, a = ra % nx;
    u64 row = ra / nx, base = row * nx * plane;
    u32 f = flags[row / c], sa = (f & 1) ? nx - 1 - a : a;
    const float* src = x + base + (u64)sa * plane;
    float* dst = out + base + (u64)a * plane;
    u32 v0 = blockIdx.x * 1024 + threadIdx.x;
    float v[4];
    u32 at[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        u32 r = v0 + 256 * k;
        if (r >= plane) { at[k] = 0xffffffffu; continue; }
        u32 b = r / nz, z = r - b * nz;
        if (f & 2) b = ny - 1 - b;
        if (f & 4) z = nz - 1 - z;
        at[k] = r;
        v[k] = src[b * nz + z];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
        if (at[k] != 0xffffffffu) dst[at[k]] = v[k];
}
// Frame gathers (transforms/cuda/temporal.rs): channel ch of item b takes channel src[b*c+ch],
// or zeros when it is negative (project/temporal.rs frames).
// grid (voxel blocks, items * c).
extern "C" __global__ void gm_frames(const float* x, float* out, const int* src, u32 c, u32 vox) {
    u32 v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vox) return;
    u64 row = blockIdx.y, item = row / c;
    int f = src[row];
    out[row * vox + v] = f < 0 ? 0.0f : x[(item * c + (u64)f) * vox + v];
}
