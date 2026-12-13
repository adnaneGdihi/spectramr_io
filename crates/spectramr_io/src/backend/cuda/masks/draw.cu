// The mask draws on the device, bitwise the host's (rng/draw.rs): entry points over runtime/rng.cu.

// One thread per chain b: permutation number indices[b] of the stream seeds[b], n items, u32.
extern "C" __global__ void dr_perm(const u64* seeds, const u64* indices, u32* out, u32 n, u32 batch) {
    u32 b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch) draw_perm(seeds[b], indices[b], out + (u64)b * n, n);
}

// Keys of sample `index` of the stream `seed` for the n weights: +inf for a weight <= 0.
extern "C" __global__ void dr_keys(u64 seed, u64 index, const double* w, double* out, u32 n) {
    u32 m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < n) out[m] = draw_weighted_key(seed, index, m, w[m]);
}

// Draw indices[b] of the below-stream seeds[b]: uniform in [0, n) on 64 bits, n >= 1.
extern "C" __global__ void dr_below(const u64* seeds, const u64* indices, u64 n, u64* out, u32 batch) {
    u32 b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch) out[b] = draw_below(seeds[b], indices[b], n);
}
