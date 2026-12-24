// What a CUDA kernel source needs before it compiles as HIP; `backend/hip/rtc.rs` puts it in front
// of every module, and NVRTC never sees it.
//
// The kernels are written for 32-lane warps and data-centre AMD GPUs run 64-lane waves, so each
// wave is treated as two warps: a mask names lanes of the caller's own half, a shuffle stays inside
// it (HIP's default width is the whole wave, which would read the other half), and a vote drops the
// other half's bits. On a 32-lane wave the half is the wave. The names are replaced by macros
// because HIP's own versions want 64-bit masks, and chipStar's clash with an overload.

__device__ __forceinline__ unsigned warp32_ballot(unsigned mask, int set) {
    return (unsigned)((unsigned long long)__ballot(set) >> (__lane_id() & 32u)) & mask;
}
__device__ __forceinline__ int warp32_any(unsigned mask, int set) {
    return warp32_ballot(mask, set) != 0u;
}
// A lane that is not active votes neither way, as on CUDA.
__device__ __forceinline__ int warp32_all(unsigned mask, int set) {
    return warp32_ballot(mask, !set) == 0u;
}
__device__ __forceinline__ void warp32_sync(unsigned = 0u) { __syncwarp(); }
template <typename T>
__device__ __forceinline__ T warp32_shfl(unsigned, T v, int lane, int width = 32) {
    return __shfl(v, lane, width);
}
template <typename T>
__device__ __forceinline__ T warp32_shfl_up(unsigned, T v, unsigned by, int width = 32) {
    return __shfl_up(v, by, width);
}
template <typename T>
__device__ __forceinline__ T warp32_shfl_down(unsigned, T v, unsigned by, int width = 32) {
    return __shfl_down(v, by, width);
}
template <typename T>
__device__ __forceinline__ T warp32_shfl_xor(unsigned, T v, int bits, int width = 32) {
    return __shfl_xor(v, bits, width);
}
#define __ballot_sync warp32_ballot
#define __any_sync warp32_any
#define __all_sync warp32_all
#define __activemask() warp32_ballot(0xffffffffu, 1)
#define __syncwarp warp32_sync
#define __shfl_sync warp32_shfl
#define __shfl_up_sync warp32_shfl_up
#define __shfl_down_sync warp32_shfl_down
#define __shfl_xor_sync warp32_shfl_xor

#ifdef __SPIRV__
// chipStar alone gives `sqrt(float)` and most of its kind the double overload, so float32 code
// would compute in float64 without a word.
#include <math.h>
// chipStar calls OpenCL's `sqrt(double)` here, which pocl 7.2 answers to 12 bits.
#define __dsqrt_rn(x) __builtin_sqrt(x)

// SPIR-V has no 128-bit integer: the operations `runtime/hypot64.cu` uses, on two words.
struct warp32_u128 {
    unsigned long long h, l;
    __device__ warp32_u128() {}
    __device__ warp32_u128(unsigned long long v) : h(0ull), l(v) {}
    __device__ warp32_u128(unsigned long long a, unsigned long long b) : h(a), l(b) {}
    __device__ explicit operator unsigned long long() const { return l; }
    __device__ explicit operator bool() const { return (h | l) != 0ull; }
};
#define U128 warp32_u128
__device__ __forceinline__ U128 operator&(U128 a, U128 b) { return U128(a.h & b.h, a.l & b.l); }
__device__ __forceinline__ U128 operator|(U128 a, U128 b) { return U128(a.h | b.h, a.l | b.l); }
__device__ __forceinline__ U128 operator<<(U128 a, unsigned s) {
    if (s == 0u) return a;
    return s < 64u ? U128(a.h << s | a.l >> (64u - s), a.l << s) : U128(a.l << (s - 64u), 0ull);
}
__device__ __forceinline__ U128 operator>>(U128 a, unsigned s) {
    if (s == 0u) return a;
    return s < 64u ? U128(a.h >> s, a.l >> s | a.h << (64u - s)) : U128(0ull, a.h >> (s - 64u));
}
__device__ __forceinline__ U128 operator+(U128 a, U128 b) {
    unsigned long long l = a.l + b.l;
    return U128(a.h + b.h + (l < a.l ? 1ull : 0ull), l);
}
__device__ __forceinline__ U128 operator*(U128 a, U128 b) {
    return U128(__umul64hi(a.l, b.l) + a.h * b.l + a.l * b.h, a.l * b.l);
}
__device__ __forceinline__ bool operator==(U128 a, U128 b) { return a.h == b.h && a.l == b.l; }
__device__ __forceinline__ bool operator!=(U128 a, U128 b) { return !(a == b); }
__device__ __forceinline__ bool operator<(U128 a, U128 b) {
    return a.h != b.h ? a.h < b.h : a.l < b.l;
}
__device__ __forceinline__ bool operator>(U128 a, U128 b) { return b < a; }
#undef U128
#define SPECTRAMR_U128 warp32_u128
#endif

// The byte width of each kernel argument: `rtc.rs` ends a module with one row per kernel (count,
// then widths), which the launch checks its arguments against. HIP 7.2 has no query for them.
struct warp32_row {
    unsigned char w[64];
};
#ifndef __SPIRV__
template <typename F> struct warp32_params;
template <typename... A> struct warp32_params<void(A...)> {
    static_assert(sizeof...(A) < 64, "a kernel with 64 or more arguments");
    static constexpr warp32_row row = {{(unsigned char)sizeof...(A), (unsigned char)sizeof(A)...}};
};
#else
// A SPIR-V kernel's type carries a calling convention that no template pattern can spell, so the
// arguments are found by asking which calls compile: `wide<S>` converts to any type of S bytes,
// `wide<0>` to any type.
template <bool, typename T> struct warp32_if {
    typedef T t;
};
template <typename T> struct warp32_if<false, T> {};
template <unsigned S> struct warp32_wide {
    template <typename T, typename = typename warp32_if<S == 0 || sizeof(T) == S, T>::t>
    __host__ __device__ operator T() const;
};
template <typename T> T&& warp32_val();
template <typename F, typename... X>
__host__ __device__ auto warp32_takes(int) -> decltype(warp32_val<F*>()(warp32_val<X>()...), char());
template <typename F, typename... X> __host__ __device__ int warp32_takes(...);
template <typename F, typename... X> constexpr unsigned warp32_count() {
    static_assert(sizeof...(X) < 64, "a kernel with 64 or more arguments");
    if constexpr (sizeof(warp32_takes<F, X...>(0)) == 1) return sizeof...(X);
    else return warp32_count<F, X..., warp32_wide<0>>();
}
template <typename T, T... J> struct warp32_seq {};
template <typename F, unsigned I, unsigned S, unsigned... J>
constexpr unsigned char warp32_size(warp32_seq<unsigned, J...> all) {
    static_assert(S < 256, "a kernel argument of 256 or more bytes");
    if constexpr (sizeof(warp32_takes<F, warp32_wide<(J == I ? S : 0)>...>(0)) == 1) return S;
    else return warp32_size<F, I, S + 1>(all);
}
template <typename F, unsigned... J>
constexpr warp32_row warp32_sizes(warp32_seq<unsigned, J...> all) {
    return {{(unsigned char)sizeof...(J), warp32_size<F, J, 1>(all)...}};
}
template <typename F> struct warp32_params {
    static constexpr warp32_row row =
        warp32_sizes<F>(__make_integer_seq<warp32_seq, unsigned, warp32_count<F>()>());
};
#endif
