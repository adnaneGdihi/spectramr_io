// Fold a stage's per-item status (int32, B) into the device's record [failed, op, item, code,
// call, pad, aux0, aux1] (int32 x 10, the aux pair float64 at byte 24): the first failing item and
// its two aux slots (`aux`, float64 (B, 2), or null), written only when the record holds no
// earlier failure. One block.
extern "C" __global__ void st_fold(const int* st, unsigned int nb, int* rec, int op, int call,
                                   const double* aux) {
    __shared__ unsigned int first[256];
    unsigned int k = nb;
    for (unsigned int i = threadIdx.x; i < nb; i += blockDim.x) {
        if (st[i] != 0) {
            k = i;
            break;
        }
    }
    first[threadIdx.x] = k;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) first[threadIdx.x] = min(first[threadIdx.x], first[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0 && first[0] < nb && rec[0] == 0) {
        rec[1] = op;
        rec[2] = (int)first[0];
        rec[3] = st[first[0]];
        rec[4] = call;
        double* ra = (double*)(rec + 6);
        ra[0] = aux ? aux[2 * first[0]] : 0.0;
        ra[1] = aux ? aux[2 * first[0] + 1] : 0.0;
        rec[0] = 1;
    }
}
