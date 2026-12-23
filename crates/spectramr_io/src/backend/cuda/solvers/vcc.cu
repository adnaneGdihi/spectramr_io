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

// out = x / |x|, 1 where x is 0.
extern "C" __global__ void vc_unit(const float2* x, float2* out, unsigned long long n,
                                   unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float2 v = x[it * n + e];
        float r = hypot_cr(v.x, v.y);
        out[it * n + e] = r > 0.f ? make_float2(v.x / r, v.y / r) : make_float2(1.f, 0.f);
    }
}

// out = i Im x.
extern "C" __global__ void vc_imaginary(const float2* x, float2* out, unsigned long long n,
                                        unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) out[it * n + e] = make_float2(0.f, x[it * n + e].y);
}
