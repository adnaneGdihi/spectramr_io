// The sparsity lane's kernels: wrapped patches, their dictionary and their orthogonal matching
// pursuit. A patch matrix is held as planes, one per pixel of the patch.

// Plane p of item i of y is x_i moved back by p's offset in the patch.
extern "C" __global__ void sp_patches(const float2* x, float2* y, unsigned h, unsigned w,
                                      unsigned side, unsigned planes) {
    ULL e = SV_E, n = (ULL)h * w;
    if (e >= n) return;
    unsigned r = (unsigned)(e / w), q = (unsigned)(e % w), m = side * side;
    SV_ITEMS(p, planes) {
        unsigned a = p % m / side, b = p % m % side;
        y[p * n + e] = x[p / m * n + (ULL)((r + a) % h) * w + (q + b) % w];
    }
}

// x = the mean over the patches that hold each pixel.
extern "C" __global__ void sp_overlap(const float2* y, float2* x, unsigned h, unsigned w,
                                      unsigned side, unsigned planes) {
    ULL e = SV_E, n = (ULL)h * w;
    if (e >= n) return;
    unsigned r = (unsigned)(e / w), q = (unsigned)(e % w), m = side * side;
    SV_ITEMS(it, planes) {
        double re = 0.0, im = 0.0;
        for (unsigned p = 0; p < m; ++p) {
            ULL at = (ULL)((r + h - p / side) % h) * w + (q + w - p % side) % w;
            float2 v = y[((ULL)it * m + p) * n + at];
            re += v.x;
            im += v.y;
        }
        x[it * n + e] = make_float2((float)(re / m), (float)(im / m));
    }
}

extern "C" __global__ void sp_widen(const float2* x, double2* y, unsigned long long n,
                                    unsigned rows) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(r, rows) {
        float2 v = x[r * n + e];
        y[r * n + e] = make_double2(v.x, v.y);
    }
}

// solvers/sparsity/host.rs::UNUSED
#define SP_UNUSED 1e-10
// d = the columns of fresh, a dictionary times e top, over their norms, where the atom is in use.
extern "C" __global__ void sp_atoms(const double2* fresh, const double* top, double e_top,
                                    float2* d, double2* wide, unsigned pixels, unsigned atoms,
                                    unsigned items) {
    ULL e = SV_E, size = (ULL)pixels * atoms;
    if (e >= size) return;
    SV_ITEMS(it, items) {
        float2 v = d[it * size + e];
        if (fresh) {
            const double2* m = fresh + it * size;
            double sum = 0.0;
            for (unsigned p = 0; p < pixels; ++p) {
                double2 z = m[(ULL)p * atoms + e % atoms];
                sum += z.x * z.x + z.y * z.y;
            }
            double norm = sqrt(sum);
            if (norm > SP_UNUSED * e_top * top[it] && norm < RT_INF_D) {
                v = make_float2((float)(m[e].x / norm), (float)(m[e].y / norm));
                d[it * size + e] = v;
            }
        }
        wide[it * size + e] = make_double2(v.x, v.y);
    }
}

__device__ __forceinline__ double2 sp_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// a conj(b)
__device__ __forceinline__ double2 sp_mulc(double2 a, double2 b) {
    return make_double2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

// solvers/sparsity/mod.rs::MAX_SPARSITY and host_coding.rs, whose steps these are.
#define SP_MAX_T 16
#define SP_DEPENDENT 1e-10
#define SP_SILENT 1e-12
extern "C" __global__ void sp_pursue(const float2* y, const float2* corr, const double2* gram,
                                     const double* floors, unsigned sparsity, unsigned pixels,
                                     unsigned atoms, unsigned long long n, unsigned items,
                                     float2* codes) {
    ULL e = SV_E;
    if (e >= n) return;
    double2 l[SP_MAX_T][SP_MAX_T], half[SP_MAX_T], code[SP_MAX_T];
    unsigned chosen[SP_MAX_T];
    SV_ITEMS(it, items) {
        const float2* c = corr + (ULL)it * atoms * n + e;
        const double2* g = gram + (ULL)it * atoms * atoms;
        float2* out = codes + (ULL)it * atoms * n + e;
        double energy = 0.0;
        for (unsigned p = 0; p < pixels; ++p) {
            float2 v = y[((ULL)it * pixels + p) * n + e];
            energy += (double)v.x * v.x + (double)v.y * v.y;
        }
        for (unsigned a = 0; a < atoms; ++a) out[a * n] = make_float2(0.f, 0.f);
        double left = energy;
        unsigned used = 0;
        while (used < sparsity && left > floors[it]) {
            unsigned best = 0;
            double size = -1.0;
            for (unsigned a = 0; a < atoms; ++a) {
                bool taken = false;
                double re = 0.0, im = 0.0;
                for (unsigned j = 0; j < used; ++j) {
                    taken |= chosen[j] == a;
                    double2 v = sp_mul(g[(ULL)a * atoms + chosen[j]], code[j]);
                    re += v.x;
                    im += v.y;
                }
                if (taken) continue;
                re = c[a * n].x - re;
                im = c[a * n].y - im;
                double v = re * re + im * im;
                if (v > size) {
                    best = a;
                    size = v;
                }
            }
            if (!(size > SP_SILENT * energy)) break;
            const double2* gb = g + (ULL)best * atoms;
            double pivot = gb[best].x, re = 0.0, im = 0.0;
            for (unsigned j = 0; j < used; ++j) {
                double2 v = gb[chosen[j]];
                for (unsigned i = 0; i < j; ++i) {
                    double2 w = sp_mulc(l[used][i], l[j][i]);
                    v.x -= w.x;
                    v.y -= w.y;
                }
                v.x /= l[j][j].x;
                v.y /= l[j][j].x;
                l[used][j] = v;
                pivot -= v.x * v.x + v.y * v.y;
                double2 w = sp_mul(v, half[j]);
                re += w.x;
                im += w.y;
            }
            if (!(pivot > SP_DEPENDENT)) break;
            pivot = sqrt(pivot);
            half[used] = make_double2((c[best * n].x - re) / pivot, (c[best * n].y - im) / pivot);
            l[used][used] = make_double2(pivot, 0.0);
            chosen[used] = best;
            left -= half[used].x * half[used].x + half[used].y * half[used].y;
            ++used;
            for (unsigned j = used; j-- > 0;) {
                double2 v = half[j];
                for (unsigned i = j + 1; i < used; ++i) {
                    double2 w = sp_mulc(code[i], l[i][j]);
                    v.x -= w.x;
                    v.y -= w.y;
                }
                code[j] = make_double2(v.x / l[j][j].x, v.y / l[j][j].x);
            }
        }
        for (unsigned j = 0; j < used; ++j)
            out[chosen[j] * n] = make_float2((float)code[j].x, (float)code[j].y);
    }
}
