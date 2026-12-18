// kt_vd_gaussian (masks/kt.rs) on the device, bitwise the host's: one block per frame. The keys
// log p - ln(-ln u) are float32 with the stream's own uniforms and Cephes `cephes_ln`, the centre
// box is +inf, and the top `budget` keys (ties to the lower index, as topk_into) become 1.0f. The
// keys live in `out` as order-preserving u32 and are overwritten by the mask.

__device__ __forceinline__ u32 kt_order(float k) {
    if (k == 0.0f) k = 0.0f;  // -0 and +0 are one key
    u32 b = __float_as_uint(k);
    return (b >> 31) ? ~b : (b | 0x80000000u);
}

// linspace_f32(-1, 1, n)[i]: the host's fused form, from either end.
__device__ __forceinline__ float kt_axis(u32 i, u32 n) {
    if (n == 1) return -1.0f;
    float step = __fdiv_rn(__fsub_rn(1.0f, -1.0f), (float)(n - 1));
    return i < n / 2 ? __fmaf_rn(step, (float)i, -1.0f) : __fmaf_rn(-step, (float)(n - i - 1), 1.0f);
}

__device__ u32 kt_count(const u32* o, u32 n, u32 lo, bool strict, u32* shared) {
    if (threadIdx.x == 0) *shared = 0;
    __syncthreads();
    u32 c = 0;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) c += strict ? o[i] > lo : o[i] >= lo;
    atomicAdd(shared, c);
    __syncthreads();
    u32 r = *shared;
    __syncthreads();
    return r;
}

// Frame f = blockIdx.x of `frames`: uniforms are draws start + f n + i of the stream `seed`;
// the centre box is rows [r0, r1) x columns [c0, c1); `budget` samples; two_s2 = 2 sigma^2.
extern "C" __global__ void kt_mask(u64 seed, u64 start, u32 h, u32 w, u32 budget, u32 r0, u32 r1,
                                   u32 c0, u32 c1, float two_s2, float lo, float hi, u32 line, float* out) {
    __shared__ u32 cnt;
    u32 n = h * w;
    u32* o = (u32*)(out + (u64)blockIdx.x * n);
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        u32 y = i / w, x = i % w;
        float key;
        if (y >= r0 && y < r1 && x >= c0 && x < c1) {
            key = __uint_as_float(0x7f800000u);
        } else {
            float a = kt_axis(y, h), b = line ? 0.0f : kt_axis(x, w);
            float log_p = __fdiv_rn(-__fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)), two_s2);
            float u = uniform_f32(k0, k1, start + (u64)blockIdx.x * n + i);
            float v = fminf(fmaxf(u, lo), hi);
            key = __fsub_rn(log_p, cephes_ln(-cephes_ln(v)));
        }
        o[i] = kt_order(key);
    }
    __syncthreads();
    if (budget == 0) {
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) o[i] = 0u;
        return;
    }
    // The budget-th largest key: the largest t with at least `budget` keys >= t.
    u32 t = 0;
    for (int bit = 31; bit >= 0; --bit)
        if (kt_count(o, n, t | (1u << bit), false, &cnt) >= budget) t |= 1u << bit;
    u32 ties = budget - kt_count(o, n, t, true, &cnt);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x)
        o[i] = o[i] > t ? __float_as_uint(1.0f) : (o[i] == t ? 2u : 0u);
    __syncthreads();
    if (threadIdx.x == 0)
        for (u32 i = 0; i < n; ++i)
            if (o[i] == 2u) {
                o[i] = ties ? __float_as_uint(1.0f) : 0u;
                ties -= ties ? 1u : 0u;
            }
}
