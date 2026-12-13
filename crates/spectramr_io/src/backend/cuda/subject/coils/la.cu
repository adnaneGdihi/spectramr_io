// Complex float64 arithmetic as num_complex 0.4 writes it (the host's `C64`), so the device
// reproduces the host's dense linear algebra bit for bit (NVRTC runs with -fmad=false):
// mul re = a.re b.re - a.im b.im, im = a.re b.im + a.im b.re; div by num_complex's
// (a conj b) / |b|^2; a complex sum folds from +0 (num_complex `Sum`), a float64 sum from -0
// (Rust's `Sum` for f64).
typedef unsigned long long u64;
#define LA_NZ (-0.0)
__device__ __forceinline__ double2 cz() { return make_double2(0.0, 0.0); }
__device__ __forceinline__ double2 cone() { return make_double2(1.0, 0.0); }
__device__ __forceinline__ double2 cadd(double2 a, double2 b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ double2 csub(double2 a, double2 b) { return make_double2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 cconj(double2 a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ double2 cneg(double2 a) { return make_double2(-a.x, -a.y); }
__device__ __forceinline__ double2 cs(double2 a, double s) { return make_double2(a.x * s, a.y * s); }
__device__ __forceinline__ double2 sc(double s, double2 a) { return make_double2(s * a.x, s * a.y); }
__device__ __forceinline__ double2 cdivr(double2 a, double s) { return make_double2(a.x / s, a.y / s); }
__device__ __forceinline__ double cnorm(double2 a) { return a.x * a.x + a.y * a.y; }
__device__ __forceinline__ double2 cdiv(double2 a, double2 b) {
    double n = cnorm(b);
    return make_double2((a.x * b.x + a.y * b.y) / n, (a.y * b.x - a.x * b.y) / n);
}
__device__ __forceinline__ double cabs64(double2 a) { return hypot64_cr(a.x, a.y); }
__device__ __forceinline__ bool cfinite(double2 a) { return isfinite(a.x) && isfinite(a.y); }
// exact.rs::cabs_gt: |z| > t from |z|^2 unless within 2^-50 of t^2.
__device__ bool cabs_gt(double2 z, double t) {
    double q = cnorm(z), t2 = t * t;
    double lo = __longlong_as_double((long long)(23) << 52), hi = __longlong_as_double((long long)(2023) << 52);
    if (t2 >= lo && t2 <= hi) {
        double e = __longlong_as_double((long long)(1023 - 50) << 52);
        if (q > t2 * (1.0 + e)) return true;
        if (q < t2 * (1.0 - e)) return false;
    }
    return cabs64(z) > t;
}
// Rust's f64::clamp(lo, hi) (NaN stays NaN).
__device__ __forceinline__ double la_clamp(double v, double lo, double hi) {
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}
