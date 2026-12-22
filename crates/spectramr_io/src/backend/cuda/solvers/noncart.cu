// The samples' kernels of the non-Cartesian lane; the NUFFT and Toeplitz ones are their owners'.

extern "C" __global__ void nc_square(const float* w, float* y, ULL n) {
    ULL e = SV_E;
    if (e < n) y[e] = w[e] * w[e];
}

extern "C" __global__ void nc_sqrt(const float* w, float* y, ULL n) {
    ULL e = SV_E;
    if (e < n) y[e] = sqrtf(w[e]);
}

extern "C" __global__ void nc_ones(float2* y, ULL n, unsigned items) {
    ULL e = SV_E;
    SV_ITEMS(it, items) {
        if (e < n) y[it * n + e] = make_float2(1.0f, 0.0f);
    }
}
