// Fold a stage's per-item status (int32, B) into the device's record, int32 x 20 as two halves
// of [flag, op, item, code, call, pad, aux0, aux1] (the aux pair float64 at byte 24 of a half).
// A positive code is an error: the first erring item goes to the first half when that half holds
// no earlier error. A negative code is a warning: the first warning item goes to the second half
// when that half holds no earlier warning, so a warning never masks a later error. `aux`,
// float64 (B, 2), or null. One block.
__device__ __forceinline__ void st_put(int* h, unsigned int k, const int* st, int op, int call,
                                       const double* aux) {
    h[1] = op;
    h[2] = (int)k;
    h[3] = st[k];
    h[4] = call;
    double* ra = (double*)(h + 6);
    ra[0] = aux ? aux[2 * k] : 0.0;
    ra[1] = aux ? aux[2 * k + 1] : 0.0;
    h[0] = 1;
}
extern "C" __global__ void st_fold(const int* st, unsigned int nb, int* rec, int op, int call,
                                   const double* aux) {
    __shared__ unsigned int first[256];
    unsigned int e = nb, w = nb;
    for (unsigned int i = threadIdx.x; i < nb; i += blockDim.x) {
        if (st[i] > 0 && e == nb) e = i;
        if (st[i] < 0 && w == nb) w = i;
    }
    e = block_fold(e, first, FoldMin());
    __syncthreads();
    w = block_fold(w, first, FoldMin());
    if (threadIdx.x == 0 && e < nb && rec[0] == 0) st_put(rec, e, st, op, call, aux);
    if (threadIdx.x == 0 && w < nb && rec[10] == 0) st_put(rec + 10, w, st, op, call, aux);
}
