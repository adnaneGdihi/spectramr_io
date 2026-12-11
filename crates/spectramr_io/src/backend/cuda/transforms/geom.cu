
// ---- Geometry (transforms/cuda/geom.rs): Flip as one gather per element ----
// flags per item: bit a set flips spatial axis a (stage/flip.rs flipped).
// grid (voxel blocks, items * c): 32-bit index math within one channel volume.
extern "C" __global__ void gm_flip(const float* x, float* out, const u32* flags, u32 c, u32 nx,
                                   u32 ny, u32 nz) {
    u32 v = blockIdx.x * blockDim.x + threadIdx.x, plane = ny * nz;
    if (v >= nx * plane) return;
    u64 row = blockIdx.y, base = row * nx * plane;
    u32 a = v / plane, r = v - a * plane, b = r / nz, z = r - b * nz;
    u32 f = flags[row / c];
    if (f & 1) a = nx - 1 - a;
    if (f & 2) b = ny - 1 - b;
    if (f & 4) z = nz - 1 - z;
    out[base + v] = x[base + (a * ny + b) * nz + z];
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
