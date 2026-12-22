
// Dictionary matching: the products are cuBLAS CGEMMs, column-major.

// x[t + v T] = y[it, t, p0 + v]: a block of voxels, one column each.
extern "C" __global__ void ft_gather(const float2* y, float2* x, unsigned t, unsigned long long hw,
                                     unsigned long long p0, unsigned nv) {
    ULL v = SV_E;
    if (v >= nv) return;
    SV_ITEMS(k, t) x[v * t + k] = y[k * hw + p0 + v];
}

// a[n + t chunk] = conj d[n, t] of a row-major chunk of atoms.
extern "C" __global__ void ft_atoms(const float2* d, float2* a, unsigned t, unsigned long long n) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(k, t) {
        float2 z = d[e * t + k];
        a[e + k * n] = make_float2(z.x, -z.y);
    }
}

extern "C" __global__ void ft_add(const float2* c, double2* g, unsigned long long n) {
    ULL e = SV_E;
    if (e >= n) return;
    g[e].x += c[e].x;
    g[e].y += c[e].y;
}

// 1 / ||a_n|| of each column-major row, 0 for an atom almost outside the subspace (under 1e-6 of
// its energy in `orig`, (n, t)); flag[0] = 1 for a zero atom.
extern "C" __global__ void ft_norms(const float2* a, const float2* orig, float* inverse,
                                    float* flag, unsigned k, unsigned t, unsigned long long n) {
    ULL e = SV_E;
    if (e >= n) return;
    float s = 0.f, whole = 0.f;
    for (unsigned j = 0; j < k; j++) {
        float2 z = a[e + j * n];
        s += z.x * z.x + z.y * z.y;
    }
    for (unsigned j = 0; j < t; j++) {
        float2 z = orig[e + j * n];
        whole += z.x * z.x + z.y * z.y;
    }
    if (!(whole > 0.f)) flag[0] = 1.f;
    inverse[e] = s > 1e-6f * whole ? 1.f / sqrtf(s) : 0.f;
}

struct FtBest {
    float score, inverse;
    unsigned atom, pad;
    float2 inner;
};

// c[n + v chunk] = <d_n, x_v>; keeps the first largest |c| / ||d_n||.
extern "C" __global__ void ft_best(const float2* c, const float* inverse, FtBest* best,
                                   unsigned long long n, unsigned long long first, unsigned nv) {
    ULL v = SV_E;
    if (v >= nv) return;
    FtBest b = best[v];
    if (first == 0) b.score = -1.f, b.atom = 0, b.inverse = 0.f, b.inner = make_float2(0.f, 0.f);
    for (ULL a = 0; a < n; a++) {
        float2 z = c[v * n + a];
        float score = sqrtf(z.x * z.x + z.y * z.y) * inverse[a];
        if (score > b.score)
            b.score = score, b.inverse = inverse[a], b.atom = (unsigned)(first + a), b.inner = z;
    }
    best[v] = b;
}

// The planes of the voxels [p0, p0 + nv): table columns, m0, match, valid, energy kept.
extern "C" __global__ void ft_picked(const FtBest* best, const float2* x, const float* table,
                                     float2* out, unsigned t, unsigned q, unsigned long long hw,
                                     unsigned long long p0, float kept, unsigned nv) {
    ULL v = SV_E;
    if (v >= nv) return;
    float size = 0.f;
    // x: the voxel before projection, so what the subspace loses shows in `match`.
    for (unsigned j = 0; j < t; j++) {
        float2 z = x[v * t + j];
        size += z.x * z.x + z.y * z.y;
    }
    size = sqrtf(size);
    float2* o = out + p0 + v;
    for (unsigned p = 0; p < q + 2; p++) o[p * hw] = FT_NAN;
    o[(q + 2) * hw] = make_float2(0.f, 0.f);
    o[(q + 3) * hw] = make_float2(kept, 0.f);
    FtBest b = best[v];
    if (!(size > 0.f) || !(b.score > 0.f)) return;
    for (unsigned p = 0; p < q; p++) o[p * hw] = make_float2(table[(ULL)b.atom * q + p], 0.f);
    float w = b.inverse * b.inverse;
    o[q * hw] = make_float2(b.inner.x * w, b.inner.y * w);
    o[(q + 1) * hw] = make_float2(b.score / size, 0.f);
    o[(q + 2) * hw] = make_float2(1.f, 0.f);
}
