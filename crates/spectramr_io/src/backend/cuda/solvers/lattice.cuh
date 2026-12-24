// The a(r) of GRAPPA lattice kernels, shared by kc_amp and gm_map; `noise_cpu.rs` holds the same
// arithmetic.

// The phase of k at pixel m of n, in half turns, exact for any k and m.
__device__ __forceinline__ double kc_turn(int k, int m, int n) {
    int r = (k * m) % n;
    return 2.0 * (r < 0 ? r + n : r) / n;
}
__device__ __forceinline__ double2 kc_phase(double half_turns) {
    double s, c;
    sincospi(half_turns, &s, &c);
    return make_double2(c, s);
}
__device__ __forceinline__ double2 kc_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// e^(-i d r) of the window's tap at pixel (mh, mw) from the centre of (nh, nw).
__device__ __forceinline__ double2 kc_shift(unsigned tap, unsigned wh, unsigned ww, int mh, int mw,
                                            unsigned nh, unsigned nw) {
    int dh = (int)(tap / ww) - (int)(wh / 2), dw = (int)(tap % ww) - (int)(ww / 2);
    return kc_phase(-(kc_turn(dh, mh, nh) + kc_turn(dw, mw, nw)));
}
// Column j of the (coils, n) weights w applied to conj(p).
__device__ __forceinline__ double2 kc_weighted(const float2* w, unsigned n, unsigned j,
                                               unsigned coils, const double2* p) {
    double2 sum = make_double2(0.0, 0.0);
    for (unsigned t = 0; t < coils; ++t) {
        float2 z = w[(ULL)t * n + j];
        double2 term = kc_mul(make_double2(z.x, z.y), make_double2(p[t].x, -p[t].y));
        sum.x += term.x;
        sum.y += term.y;
    }
    return sum;
}
