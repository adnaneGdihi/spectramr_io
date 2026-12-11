
// ---- Radix selection of order statistics on the device (degrade/cuda/levels.rs,
// transforms/cuda/lesion.rs): keys are u32 in value order; nothing sorts, nothing syncs. ----
// Radix selection of two ranks per sample, 8 bits a pass: state per sample (prefix0, rank0,
// prefix1, rank1, nan), histograms (2 x 256) per sample.
extern "C" __global__ void q_init(unsigned* state, unsigned* hist, unsigned b, unsigned r0,
                                  unsigned r1) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b) {
        unsigned* st = state + 5 * i;
        st[0] = 0; st[1] = r0; st[2] = 0; st[3] = r1; st[4] = 0;
    }
    if (i < 512 * b) hist[i] = 0;
}
extern "C" __global__ void q_hist(const unsigned* keys, unsigned per, unsigned shift,
                                  unsigned* state, unsigned* hist) {
    __shared__ unsigned h[512];
    for (unsigned t = threadIdx.x; t < 512; t += blockDim.x) h[t] = 0;
    __syncthreads();
    unsigned s = blockIdx.y;
    const unsigned* k = keys + (unsigned long long)s * per;
    unsigned p0 = state[5 * s], p1 = state[5 * s + 2];
    bool nan = false;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < per; i += gridDim.x * blockDim.x) {
        unsigned key = k[i];
        if (shift == 24) {
            nan |= key > 0x7f800000u;
            atomicAdd(h + (key >> 24), 1u);
            atomicAdd(h + 256 + (key >> 24), 1u);
        } else {
            unsigned hb = shift + 8, d = (key >> shift) & 255u;
            if ((key >> hb) == (p0 >> hb)) atomicAdd(h + d, 1u);
            if ((key >> hb) == (p1 >> hb)) atomicAdd(h + 256 + d, 1u);
        }
    }
    if (nan) atomicOr(state + 5 * s + 4, 1u);
    __syncthreads();
    for (unsigned t = threadIdx.x; t < 512; t += blockDim.x)
        if (h[t]) atomicAdd(hist + 512 * s + t, h[t]);
}
extern "C" __global__ void q_pick(unsigned* hist, unsigned* state, unsigned b, unsigned shift) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * b) return;
    unsigned s = i / 2, r = i % 2;
    unsigned* h = hist + 512 * s + 256 * r;
    unsigned* st = state + 5 * s + 2 * r;
    unsigned rank = st[1], cum = 0, d = 0;
    for (; d < 255; ++d) {
        if (rank < cum + h[d]) break;
        cum += h[d];
    }
    st[0] |= d << shift;
    st[1] = rank - cum;
    for (unsigned t = 0; t < 256; ++t) h[t] = 0;
}
// The two ranks of torch's quantile `q` over each sample's `count` keys (quantile.rs::ranks_of:
// rule 1 ranks in float64, else in float32), and the weight; a sample with no key keeps rank 0.
extern "C" __global__ void q_init_count(unsigned* state, unsigned* hist, float* weight,
                                        const unsigned* count, unsigned b, float q,
                                        unsigned rule_f64) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b) {
        unsigned m = count[i], lo = 0, hi = 0;
        float w = 0.f;
        if (m > 0) {
            if (rule_f64) {
                double pos = __dmul_rn((double)q, (double)(m - 1));
                double f = floor(pos);
                lo = (unsigned)f; hi = (unsigned)ceil(pos); w = __double2float_rn(__dsub_rn(pos, f));
            } else {
                float pos = __fmul_rn(q, (float)(m - 1));
                float f = floorf(pos);
                lo = (unsigned)f; hi = (unsigned)ceilf(pos); w = __fsub_rn(pos, f);
            }
        }
        unsigned* st = state + 5 * i;
        st[0] = 0; st[1] = lo; st[2] = 0; st[3] = hi; st[4] = 0;
        weight[i] = w;
    }
    if (i < 512 * b) hist[i] = 0;
}
