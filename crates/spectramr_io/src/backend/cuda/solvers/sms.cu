// slice-GRAPPA (`solvers/kspace/sms`): the CAIPI phase, the calibration channels, the normal
// equations assembled from one Gram matrix and the zero padding of the planes.

// exp(-2 pi i d m), m the frequency of point p of an (h, w) plane along w or h.
__device__ __forceinline__ float2 sm_phase(float d, unsigned p, unsigned h, unsigned w,
                                           unsigned along_w) {
    int m = along_w ? (int)(p % w) - (int)(w / 2) : (int)(p / w) - (int)(h / 2);
    double s, c;
    sincospi(-2.0 * (double)d * m, &s, &c);
    return make_float2((float)c, (float)s);
}

__device__ __forceinline__ float2 sm_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// out (items, slices + 1, coils, h, w): channel 0 the sum of the phased slices, 1 + s slice s.
extern "C" __global__ void sm_channels(const float2* x, const float* shifts, float2* out,
                                       unsigned slices, unsigned coils, unsigned h, unsigned w,
                                       unsigned along_w, unsigned lead, unsigned items) {
    ULL e = SV_E, hw = (ULL)h * w, slice = coils * hw;
    if (e >= (slices + 1) * slice) return;
    unsigned channel = (unsigned)(e / slice), p = (unsigned)(e % hw);
    ULL rest = e % slice;
    SV_ITEMS(it, items) {
        const float2* in = x + (ULL)(it % lead) * slices * slice;
        float2 v = make_float2(0.f, 0.f);
        unsigned from = channel ? channel - 1 : 0, to = channel ? channel : slices;
        for (unsigned s = from; s < to; ++s) {
            float2 t = sm_mul(in[s * slice + rest], sm_phase(shifts[s], p, h, w, along_w));
            v.x += t.x;
            v.y += t.y;
        }
        out[(ULL)it * (slices + 1) * slice + e] = v;
    }
}

// x (items, slices, coils, h, w) *= conj(phase of its slice).
extern "C" __global__ void sm_unshift(float2* x, const float* shifts, unsigned slices,
                                      unsigned coils, unsigned h, unsigned w, unsigned along_w,
                                      unsigned items) {
    ULL e = SV_E, hw = (ULL)h * w, n = slices * (coils * hw);
    if (e >= n) return;
    float d = shifts[(unsigned)(e / (coils * hw))];
    float2 p = sm_phase(d, (unsigned)(e % hw), h, w, along_w);
    p.y = -p.y;
    SV_ITEMS(it, items) x[it * n + e] = sm_mul(x[it * n + e], p);
}

// out[i][j] = sum_p gram[map_p(i)][map_p(j)]; an entry 0xffffffff adds nothing.
extern "C" __global__ void sm_assemble(const unsigned* map, const double2* gram, double2* out,
                                       unsigned parts, unsigned n, unsigned from, unsigned first,
                                       unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)n * n) return;
    unsigned i = (unsigned)(e / n), j = (unsigned)(e % n);
    SV_ITEMS(it, items) {
        const double2* g = gram + (first + it) * (ULL)from * from;
        double2 v = make_double2(0.0, 0.0);
        for (unsigned p = 0; p < parts; ++p) {
            unsigned a = map[p * n + i], b = map[p * n + j];
            if (a == 0xffffffffu || b == 0xffffffffu) continue;
            double2 t = g[(ULL)a * from + b];
            v.x += t.x;
            v.y += t.y;
        }
        out[(first + it) * (ULL)n * n + e] = v;
    }
}

// planes (h, w) rectangles between x and out; the other side is (ph, pw) with the rectangle at
// (top, left). Without crop, out is (ph, pw) and zero outside it.
extern "C" __global__ void sm_pad(const float2* x, float2* out, unsigned h, unsigned w,
                                  unsigned ph, unsigned pw, unsigned top, unsigned left,
                                  unsigned crop, unsigned planes) {
    ULL e = SV_E, n = crop ? (ULL)h * w : (ULL)ph * pw;
    if (e >= n) return;
    unsigned i = (unsigned)(e / (crop ? w : pw)), j = (unsigned)(e % (crop ? w : pw));
    // Of the large plane; unsigned, so a point before the rectangle is outside it too.
    unsigned a = crop ? i : i - top, b = crop ? j : j - left;
    bool inside = a < h && b < w;
    ULL from = crop ? (ULL)(i + top) * pw + j + left : (ULL)a * w + b;
    ULL size = crop ? (ULL)ph * pw : (ULL)h * w;
    SV_ITEMS(q, planes) out[q * n + e] = inside ? x[q * size + from] : make_float2(0.f, 0.f);
}
