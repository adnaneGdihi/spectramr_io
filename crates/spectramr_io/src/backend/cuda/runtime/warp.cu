// ---- warp-combined atomics (backend/cuda/runtime), shared by every NVRTC module that reduces ----
// Per-element atomics on one per-sample address serialise at the L2; a full warp whose lanes share
// the address combines first (max, min, or and integer add are order-free, so no bit moves).
__device__ __forceinline__ bool warp_shared(const void* p) {
    if (__activemask() != 0xffffffffu) return false;
    unsigned long long a = (unsigned long long)p;
    return __all_sync(0xffffffffu, __shfl_sync(0xffffffffu, a, 0) == a);
}
__device__ __forceinline__ unsigned lane_id() {
#ifdef __HIP__
    return __lane_id() & 31u;
#else
    unsigned l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
#endif
}
__device__ __forceinline__ unsigned or_bits(unsigned a, unsigned b) { return a | b; }
#define WARP_ATOMIC(name, op, atom)                                                \
    __device__ __forceinline__ void name(unsigned* p, unsigned v) {                \
        if (!warp_shared(p)) { atom(p, v); return; }                               \
        for (int o = 16; o; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o)); \
        if (lane_id() == 0) atom(p, v);                                            \
    }
WARP_ATOMIC(warp_max, max, atomicMax)
WARP_ATOMIC(warp_min, min, atomicMin)
WARP_ATOMIC(warp_or, or_bits, atomicOr)
__device__ __forceinline__ void warp_count(unsigned* p, bool set) {
    if (!warp_shared(p)) { if (set) atomicAdd(p, 1u); return; }
    unsigned n = __popc(__ballot_sync(0xffffffffu, set));
    if (lane_id() == 0 && n) atomicAdd(p, n);
}
