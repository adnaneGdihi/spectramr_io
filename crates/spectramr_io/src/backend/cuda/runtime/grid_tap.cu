// torch's 2-D bilinear grid_sample tap rule, zeros padding, align_corners false
// (kernels/interp/grid_sample_rows.rs `Taps2`), for the rotation grid point of base axes
// (bx, by) under (cos, sin): one owner for degrade's rigid motion and the subject rotation.
struct GtTaps {
    long long ix, iy;  // north-west tap
    bool v[4];         // nw, ne, sw, se inside the plane
    float w[4];
    bool nan;          // a NaN fraction: every output part is `nanv`
    float nanv;
};

__device__ __forceinline__ GtTaps gt_taps(float bx, float by, float co, float si, unsigned h,
                                          unsigned w) {
    GtTaps t;
    float gx = __fadd_rn(__fmul_rn(bx, co), __fmul_rn(by, -si));
    float gy = __fadd_rn(__fmul_rn(bx, si), __fmul_rn(by, co));
    float fx = __fmaf_rn(__fadd_rn(gx, 1.0f), (float)w / 2.0f, -0.5f);
    float fy = __fmaf_rn(__fadd_rn(gy, 1.0f), (float)h / 2.0f, -0.5f);
    float xw = floorf(fx), yn = floorf(fy);
    float we = __fsub_rn(fx, xw), ns = __fsub_rn(fy, yn);
    t.nan = isnan(we) || isnan(ns);
    t.nanv = isnan(we) ? we : ns;
    float e = __fsub_rn(1.0f, we), so = __fsub_rn(1.0f, ns);
    t.ix = (long long)xw;
    t.iy = (long long)yn;
    bool vw = t.ix >= 0 && t.ix < w, ve = t.ix + 1 >= 0 && t.ix + 1 < w;
    bool vn = t.iy >= 0 && t.iy < h, vs = t.iy + 1 >= 0 && t.iy + 1 < h;
    t.v[0] = vw && vn;
    t.v[1] = ve && vn;
    t.v[2] = vw && vs;
    t.v[3] = ve && vs;
    t.w[0] = __fmul_rn(so, e);
    t.w[1] = __fmul_rn(so, we);
    t.w[2] = __fmul_rn(ns, e);
    t.w[3] = __fmul_rn(ns, we);
    return t;
}

// One real part from its four taps (zero where outside), in torch's FMA order.
__device__ __forceinline__ float gt_mix(const GtTaps& t, float t0, float t1, float t2, float t3) {
    float v = __fmaf_rn(t1, t.w[1], __fmul_rn(t0, t.w[0]));
    return __fmaf_rn(t3, t.w[3], __fmaf_rn(t2, t.w[2], v));
}
