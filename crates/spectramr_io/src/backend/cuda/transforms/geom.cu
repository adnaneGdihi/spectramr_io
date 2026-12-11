
// ---- Geometry (transforms/cuda/geom.rs): Flip as one gather per element ----
// flags per item: bit a set flips spatial axis a (stage/flip.rs flipped).
extern "C" __global__ void gm_flip(const float* x, float* out, const u32* flags, u32 c, u32 nx,
                                   u32 ny, u32 nz, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 vox = (u64)nx * ny * nz, item = i / ((u64)c * vox), v = i % vox;
    u32 a = (u32)(v / ((u64)ny * nz)), b = (u32)((v / nz) % ny), z = (u32)(v % nz);
    u32 f = flags[item];
    if (f & 1) a = nx - 1 - a;
    if (f & 2) b = ny - 1 - b;
    if (f & 4) z = nz - 1 - z;
    out[i] = x[(i - v) + ((u64)a * ny + b) * nz + z];
}
