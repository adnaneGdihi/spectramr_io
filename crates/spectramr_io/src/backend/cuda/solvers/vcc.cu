// Virtual conjugate coils (`solvers/kspace/augment`): the doubled coil array, the unit phase and the
// imaginary part of an image.

// out (items, 2 coils, h, w) = [x, conj x], the conjugate read at -k when mirror is set.
extern "C" __global__ void vc_conjugate(const float2* x, float2* out, unsigned coils, unsigned h,
                                        unsigned w, unsigned mirror, unsigned items) {
    ULL e = SV_E, n = (ULL)coils * h * w;
    if (e >= 2 * n) return;
    unsigned p = (unsigned)(e % ((ULL)h * w)), i = p / w, j = p % w;
    unsigned q = mirror ? (2 * (h / 2) + h - i) % h * w + (2 * (w / 2) + w - j) % w : p;
    ULL from = e < n ? e : e - n - p + q;
    float sign = e < n ? 1.f : -1.f;
    SV_ITEMS(it, items) {
        float2 v = x[it * n + from];
        out[it * 2 * n + e] = make_float2(v.x, sign * v.y);
    }
}

// out = x / |x|, 1 where |x| <= floor times the largest of its plane of n elements: a block per
// plane, which reduces its own peak.
extern "C" __global__ void vc_unit(const float2* x, float2* out, float floor,
                                   unsigned long long n, unsigned planes) {
    __shared__ float top[1024];
    for (unsigned q = blockIdx.y; q < planes; q += gridDim.y) {
        const float2* v = x + q * n;
        float own = 0.f;
        for (ULL e = threadIdx.x; e < n; e += blockDim.x) own = fmaxf(own, hypot_cr(v[e].x, v[e].y));
        top[threadIdx.x] = own;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (unsigned i = 1; i < blockDim.x; ++i) own = fmaxf(own, top[i]);
            top[0] = own;
        }
        __syncthreads();
        float low = floor * top[0];
        for (ULL e = threadIdx.x; e < n; e += blockDim.x) {
            float r = hypot_cr(v[e].x, v[e].y);
            out[q * n + e] =
                r > low ? make_float2(v[e].x / r, v[e].y / r) : make_float2(1.f, 0.f);
        }
        __syncthreads();
    }
}

// out = i Im x.
extern "C" __global__ void vc_imaginary(const float2* x, float2* out, unsigned long long n,
                                        unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) out[it * n + e] = make_float2(0.f, x[it * n + e].y);
}
