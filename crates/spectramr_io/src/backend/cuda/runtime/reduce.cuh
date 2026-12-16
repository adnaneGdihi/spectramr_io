// The one shared-memory block fold: blockDim.x (a power of two, at most the length of `sh`)
// values combined pairwise, stride halving, so every caller folds in the same fixed order and
// a run is bitwise repeatable. Every thread gets the result; `sh` is free again after a
// __syncthreads().
template <typename T, typename F> __device__ __forceinline__ T block_fold(T v, T* sh, F op) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = op(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    return sh[0];
}
struct FoldAdd {
    template <typename T> __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};
struct FoldMin {
    template <typename T> __device__ __forceinline__ T operator()(T a, T b) const { return b < a ? b : a; }
};
