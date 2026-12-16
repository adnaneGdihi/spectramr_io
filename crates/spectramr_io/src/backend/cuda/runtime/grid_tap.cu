// The rotation grid point of base axes (bx, by) under (cos, sin), with grid_sample's 2-D taps for
// zeros padding, align_corners false (gs_taps of runtime/interp.cuh): one owner for degrade's rigid
// motion and the subject rotation.
__device__ __forceinline__ GsTaps gt_taps(float bx, float by, float co, float si, unsigned h,
                                          unsigned w) {
    float gx = __fadd_rn(__fmul_rn(bx, co), __fmul_rn(by, -si));
    float gy = __fadd_rn(__fmul_rn(bx, si), __fmul_rn(by, co));
    return gs_taps(gs_src(gx, w, 0, 0), gs_src(gy, h, 0, 0), h, w);
}
