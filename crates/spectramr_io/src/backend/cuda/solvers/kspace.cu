// The calibrated k-space lane (`solvers/kspace`): the calibration windows, one Cholesky ridge solve
// per block, the gathers around the dense products (cuBLAS) and the image-space kernels.

// a[column][r] = conj(v_r[column]) in window order, so that A^H A of `a` as a column-major matrix is
// the row-major Gram matrix sum_r conj(v_r[i]) v_r[j].
extern "C" __global__ void kc_windows(const float2* y, double2* a, unsigned coils, unsigned ww,
                                      unsigned u, unsigned long long hw, unsigned w, unsigned top,
                                      unsigned left, unsigned across, unsigned rows,
                                      unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)u * rows) return;
    unsigned column = (unsigned)(e / rows), r = (unsigned)(e % rows);
    ULL at = (ULL)(column % coils) * hw + (ULL)(column / coils / ww) * w + column / coils % ww
             + (ULL)(top + r / across) * w + left + r % across;
    SV_ITEMS(it, items) {
        float2 v = y[(first + it) * (ULL)coils * hw + at];
        a[it * (ULL)u * rows + e] = make_double2(v.x, -(double)v.y);
    }
}

__device__ __forceinline__ double2 kc_sub_mul(double2 z, double2 a, double2 b) {  // z - a b
    return make_double2(z.x - (a.x * b.x - a.y * b.y), z.y - (a.x * b.y + a.y * b.x));
}

// One block per matrix: (G[P, P] + lam ||.||_F / n I) W = G[P, T] by Cholesky; NaN weights when it
// is not positive definite. Matrix q is system q % systems of item first + q / systems.
extern "C" __global__ void kc_ridge(const double2* gram, const unsigned* start,
                                    const unsigned* sources, const unsigned* targets, unsigned u,
                                    unsigned nt, unsigned nmax, double lam, float2* weights,
                                    unsigned long long per, unsigned first, unsigned systems,
                                    unsigned done, double2* scratch) {
    __shared__ double sh[256];
    unsigned q = done + blockIdx.x, item = first + q / systems, s = q % systems;
    unsigned n = start[s + 1] - start[s], t = threadIdx.x, step = blockDim.x;
    const unsigned* src = sources + start[s];
    const double2* g = gram + item * (ULL)u * u;
    double2* a = scratch + blockIdx.x * (ULL)nmax * (nmax + nt);
    double2* b = a + (ULL)nmax * nmax;
    double square = 0.0;
    for (ULL e = t; e < (ULL)n * n; e += step) {
        double2 v = g[(ULL)src[e / n] * u + src[e % n]];
        a[e] = v;
        square += v.x * v.x + v.y * v.y;
    }
    for (ULL e = t; e < (ULL)n * nt; e += step)
        b[e] = g[(ULL)src[e / nt] * u + targets[s * nt + e % nt]];
    double load = lam * sqrt(block_fold(square, sh, FoldAdd())) / n;
    __syncthreads();
    for (unsigned i = t; i < n; i += step) a[(ULL)i * n + i].x += load;
    // A pivot below this is rank deficiency of complex64 samples, as on the host.
    double diag = 0.0;
    for (unsigned i = t; i < n; i += step) diag = max(diag, a[(ULL)i * n + i].x);
    double floor = 1e-12 * block_fold(diag, sh, SvMax());
    bool failed = false;
    for (unsigned k = 0; k < n; ++k) {
        __syncthreads();
        double d = a[(ULL)k * n + k].x;
        failed |= !(d > floor);
        double r = sqrt(d);
        __syncthreads();
        if (t == 0) a[(ULL)k * n + k] = make_double2(r, 0.0);
        for (unsigned i = k + 1 + t; i < n; i += step) {
            a[(ULL)i * n + k].x /= r;
            a[(ULL)i * n + k].y /= r;
        }
        __syncthreads();
        for (unsigned i = k + 1 + t; i < n; i += step) {
            double2 lik = a[(ULL)i * n + k];
            for (unsigned j = k + 1; j <= i; ++j) {
                double2 ljk = a[(ULL)j * n + k];
                ljk.y = -ljk.y;
                a[(ULL)i * n + j] = kc_sub_mul(a[(ULL)i * n + j], lik, ljk);
            }
        }
    }
    // L z = b, then L^H x = z.
    for (unsigned back = 0; back < 2; ++back) {
        for (unsigned step_k = 0; step_k < n; ++step_k) {
            unsigned k = back ? n - 1 - step_k : step_k;
            __syncthreads();
            double d = a[(ULL)k * n + k].x;
            for (unsigned c = t; c < nt; c += step) {
                b[(ULL)k * nt + c].x /= d;
                b[(ULL)k * nt + c].y /= d;
            }
            __syncthreads();
            unsigned rest = n - 1 - step_k;
            for (ULL e = t; e < (ULL)rest * nt; e += step) {
                unsigned i = back ? (unsigned)(e / nt) : k + 1 + (unsigned)(e / nt), c = e % nt;
                double2 l = back ? a[(ULL)k * n + i] : a[(ULL)i * n + k];
                if (back) l.y = -l.y;
                b[(ULL)i * nt + c] = kc_sub_mul(b[(ULL)i * nt + c], l, b[(ULL)k * nt + c]);
            }
        }
    }
    // Stored transposed, (nt, n): the matrix that multiplies the sources.
    float2* w = weights + item * per + (ULL)start[s] * nt;
    float nan = __int_as_float(0x7fc00000);
    for (ULL e = t; e < (ULL)n * nt; e += step) {
        double2 v = b[(e % n) * nt + e / n];
        w[e] = failed ? make_float2(nan, nan) : make_float2((float)v.x, (float)v.y);
    }
}

// source[item][k][p] = y[source_k, point_p + offset_k]: the column-major (count, n) matrix.
extern "C" __global__ void kc_gather(const float2* y, const unsigned* offsets, unsigned taps,
                                     const unsigned* points, unsigned count, unsigned coils,
                                     unsigned long long hw, float2* source, unsigned first,
                                     unsigned items) {
    ULL e = SV_E, n = (ULL)taps * coils;
    if (e >= n * count) return;
    unsigned k = (unsigned)(e / count);
    ULL at = (ULL)(k % coils) * hw + (points[e % count] + offsets[k / coils]);
    SV_ITEMS(it, items) source[it * n * count + e] = y[(first + it) * (ULL)coils * hw + at];
}

// out[coil, point_p] = result[coil][p].
extern "C" __global__ void kc_place(const float2* result, const unsigned* points, unsigned count,
                                    unsigned coils, unsigned long long hw, float2* out,
                                    unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)count * coils) return;
    ULL to = (ULL)(e / count) * hw + points[e % count];
    SV_ITEMS(it, items) out[(first + it) * (ULL)coils * hw + to] = result[it * (ULL)count * coils + e];
}

// kernels[source][target][position] = W_target[tap, source]; -1 at the centre of the diagonal.
extern "C" __global__ void kc_scatter(const float2* weights, unsigned long long per,
                                      const unsigned* start, const unsigned* sources,
                                      unsigned total, unsigned coils, unsigned long long hw,
                                      unsigned centre, const unsigned* positions, float2* kernels,
                                      unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)total + coils) return;
    SV_ITEMS(it, items) {
        ULL item = first + it;
        float2* k = kernels + item * coils * coils * hw;
        if (e >= total) {
            unsigned c = (unsigned)(e - total);
            k[(ULL)(c * coils + c) * hw + centre] = make_float2(-1.f, 0.f);
        } else {
            unsigned target = 0;
            while (start[target + 1] <= e) ++target;
            unsigned column = sources[e], tap = column / coils, source = column % coils;
            k[(ULL)(source * coils + target) * hw + positions[tap]] = weights[item * per + e];
        }
    }
}

// out[c, point_q] = sum_j W_s[c, j] y[coil_j, point_q + offset_j] with s = pattern[q]: patterns of
// a few points each in one launch.
extern "C" __global__ void kc_points(const float2* y, const float2* weights,
                                     unsigned long long per, const unsigned* start,
                                     const unsigned* sources, const unsigned* offsets,
                                     const unsigned* points, const unsigned* pattern,
                                     unsigned count, unsigned coils, unsigned long long hw,
                                     float2* out, unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)count * coils) return;
    unsigned q = (unsigned)(e / coils), c = (unsigned)(e % coils), s = pattern[q];
    unsigned from = start[s], n = start[s + 1] - from;
    SV_ITEMS(it, items) {
        ULL item = first + it;
        const float2* w = weights + item * per + (ULL)from * coils + (ULL)c * n;
        const float2* data = y + item * coils * hw;
        float re = 0.f, im = 0.f;
        for (unsigned j = 0; j < n; ++j) {
            unsigned column = sources[from + j];
            float2 v = data[(ULL)(column % coils) * hw + (points[q] + offsets[column / coils])];
            re += w[j].x * v.x - w[j].y * v.y;
            im += w[j].x * v.y + w[j].y * v.x;
        }
        out[item * coils * hw + c * hw + points[q]] = make_float2(re, im);
    }
}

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

// probe[item][q coils + c]: the image of coil c at pixel q of the (nh, nw) grid, from the central
// (height, width) samples of the calibration block.
extern "C" __global__ void kc_probe(const float2* y, double2* probe, unsigned long long per,
                                    unsigned coils, unsigned h, unsigned w, unsigned top,
                                    unsigned left, unsigned height, unsigned width, unsigned nh,
                                    unsigned nw, unsigned first, unsigned items) {
    ULL e = SV_E;
    if (e >= (ULL)nh * nw * coils) return;
    unsigned q = (unsigned)(e / coils), c = (unsigned)(e % coils);
    int mh = (int)(q / nw) - (int)(nh / 2), mw = (int)(q % nw) - (int)(nw / 2);
    SV_ITEMS(it, items) {
        ULL item = first + it;
        const float2* plane = y + (item * coils + c) * (ULL)h * w;
        double2 sum = make_double2(0.0, 0.0);
        for (unsigned a = 0; a < height; ++a) {
            for (unsigned b = 0; b < width; ++b) {
                unsigned i = top + a, j = left + b;
                double turn = kc_turn((int)i - (int)(h / 2), mh, nh)
                              + kc_turn((int)j - (int)(w / 2), mw, nw);
                float2 v = plane[(ULL)i * w + j];
                double2 z = kc_mul(make_double2(v.x, v.y), kc_phase(turn));
                sum.x += z.x;
                sum.y += z.y;
            }
        }
        probe[item * per + e] = sum;
    }
}

// (g^2, power) of every pixel, after the pixels' probes: v = (I + W^T e^(-i d r)) conj(p).
extern "C" __global__ void kc_amp(const float2* weights, unsigned long long wper,
                                  const unsigned* start, const unsigned* sources, unsigned systems,
                                  double2* probe, unsigned long long per, unsigned coils,
                                  unsigned wh, unsigned ww, unsigned nh, unsigned nw,
                                  unsigned first, unsigned items) {
    ULL q = SV_E, pixels = (ULL)nh * nw;
    if (q >= pixels) return;
    int mh = (int)(q / nw) - (int)(nh / 2), mw = (int)(q % nw) - (int)(nw / 2);
    SV_ITEMS(it, items) {
        ULL item = first + it;
        const double2* p = probe + item * per + q * coils;
        double out = 0.0, power = 0.0;
        for (unsigned source = 0; source < coils; ++source) {
            double2 v = make_double2(p[source].x, -p[source].y);
            power += v.x * v.x + v.y * v.y;
            for (unsigned s = 0; s < systems; ++s) {
                unsigned from = start[s], n = start[s + 1] - from;
                const float2* w = weights + item * wper + (ULL)from * coils;
                for (unsigned j = source; j < n; j += coils) {
                    unsigned tap = sources[from + j] / coils;
                    int dh = (int)(tap / ww) - (int)(wh / 2), dw = (int)(tap % ww) - (int)(ww / 2);
                    double2 shift = kc_phase(-(kc_turn(dh, mh, nh) + kc_turn(dw, mw, nw)));
                    double2 sum = make_double2(0.0, 0.0);
                    for (unsigned t = 0; t < coils; ++t) {
                        float2 z = w[(ULL)t * n + j];
                        double2 term = kc_mul(make_double2(z.x, z.y), make_double2(p[t].x, -p[t].y));
                        sum.x += term.x;
                        sum.y += term.y;
                    }
                    double2 added = kc_mul(sum, shift);
                    v.x += added.x;
                    v.y += added.y;
                }
            }
            out += v.x * v.x + v.y * v.y;
        }
        double r = systems + 1.0;  // as noise_cpu.rs
        probe[item * per + pixels * coils + q] = make_double2(out / power / (r * r), power);
    }
}

// out[item]: the root of the 95th percentile of g^2 over the object, by the rank of every pixel.
// Nothing is written where the object is empty or holds a NaN.
extern "C" __global__ void kc_p95(const double2* probe, unsigned long long per, unsigned coils,
                                  unsigned pixels, double* out, unsigned first, unsigned items) {
    ULL a = SV_E;
    if (a >= pixels) return;
    SV_ITEMS(it, items) {
        const double2* r = probe + (first + it) * per + (ULL)pixels * coils;
        double top = 0.0;
        for (unsigned b = 0; b < pixels; ++b) top = max(top, r[b].y);
        double least = 0.05 * top;
        if (!(r[a].y > 0.0 && r[a].y >= least)) continue;
        unsigned object = 0, rank = 0;
        bool bad = false;
        for (unsigned b = 0; b < pixels; ++b) {
            if (!(r[b].y > 0.0 && r[b].y >= least)) continue;
            ++object;
            bad |= r[b].x != r[b].x;
            rank += r[b].x < r[a].x || (r[b].x == r[a].x && b < a);
        }
        if (!bad && rank == object * 95 / 100) out[first + it] = sqrt(r[a].x);
    }
}
