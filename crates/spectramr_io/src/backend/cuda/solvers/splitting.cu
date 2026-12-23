// The kernels of the splitting lane: differences, the group prox and pointwise projections. The
// strides and the float32 arithmetic are the host's (`solvers/splitting/cpu.rs`).

// The indices of the added and of the subtracted term of S x at index i of n; false: the term is 0.
__device__ __forceinline__ void sp_taps(unsigned i, unsigned n, unsigned adj, unsigned neu,
                                        unsigned& p, unsigned& m, bool& has_p, bool& has_m) {
    has_p = true;
    has_m = true;
    if (!adj) {
        m = i;
        p = i + 1 == n ? 0 : i + 1;
        if (neu && i + 1 == n) has_p = has_m = false;
    } else {
        p = i == 0 ? n - 1 : i - 1;
        m = i;
        if (neu) {
            has_p = i > 0;
            has_m = i + 1 < n;
        }
    }
}

// y = (add ? y : 0) + k S x over blocks of m elements; x and y point at their block, nx and ny are
// the items' strides.
extern "C" __global__ void sp_stencil(const float2* x, float2* y, unsigned h, unsigned w,
                                      unsigned along, unsigned adj, unsigned neu, float k,
                                      unsigned add, unsigned long long m, unsigned long long nx,
                                      unsigned long long ny, unsigned items) {
    ULL e = SV_E;
    if (e >= m) return;
    unsigned plane = (unsigned)(e % ((ULL)h * w));
    unsigned row = plane / w, col = plane % w;
    ULL base = e - plane;
    ULL at_p = e, at_m = e;
    bool has_p = true, has_m = false;
    if (along != 0) {
        unsigned p, q;
        sp_taps(along == 1 ? row : col, along == 1 ? h : w, adj, neu, p, q, has_p, has_m);
        at_p = base + (along == 1 ? (ULL)p * w + col : (ULL)row * w + p);
        at_m = base + (along == 1 ? (ULL)q * w + col : (ULL)row * w + q);
    }
    SV_ITEMS(it, items) {
        const float2* u = x + it * nx;
        float2 a = has_p ? u[at_p] : make_float2(0.f, 0.f);
        float2 b = has_m ? u[at_m] : make_float2(0.f, 0.f);
        float2 v = make_float2((a.x - b.x) * k, (a.y - b.y) * k);
        float2* out = y + it * ny + e;
        if (add) v = make_float2(out->x + v.x, out->y + v.y);
        *out = v;
    }
}

// Soft threshold (0), projection on the ball (1), norm (2), hard threshold (3) or 1 above it (4) of
// each element's comps components, blocks of m elements.
extern "C" __global__ void sp_group(const double* rs, double rk, float2* x, unsigned comps,
                                    unsigned op, unsigned h, unsigned w, unsigned ch, unsigned cw,
                                    unsigned long long m, unsigned items) {
    ULL e = SV_E;
    if (e >= m || sv_in(e, h, w, ch, cw)) return;
    ULL n = m * comps;
    SV_ITEMS(it, items) {
        float2* v = x + it * n + e;
        double sum = 0.0;
        for (unsigned c = 0; c < comps; ++c) {
            float2 z = v[c * m];
            sum += (double)z.x * z.x + (double)z.y * z.y;
        }
        double g = sqrt(sum), r = sv_coef(rs, rk, it);
        if (op == 2 || op == 4) {
            v[0] = make_float2(op == 2 ? (float)g : g > r ? 1.f : 0.f, 0.f);
            for (unsigned c = 1; c < comps; ++c) v[c * m] = make_float2(0.f, 0.f);
            continue;
        }
        float f = op == 0   ? (float)(g > r ? 1.0 - r / g : 0.0)
                  : op == 1 ? (float)(g > r ? r / g : 1.0)
                            : (g > r ? 1.f : 0.f);
        for (unsigned c = 0; c < comps; ++c) {
            float2 z = v[c * m];
            v[c * m] = make_float2(z.x * f, z.y * f);
        }
    }
}

// x / max(|x|, floor peak) with the peak of each plane of n elements, 0 where that is 0: a block per
// plane.
extern "C" __global__ void sp_floor(float2* x, double floor, unsigned long long n, unsigned planes) {
    __shared__ double top[1024];
    for (unsigned q = blockIdx.y; q < planes; q += gridDim.y) {
        float2* v = x + q * n;
        double own = 0.0;
        for (ULL e = threadIdx.x; e < n; e += blockDim.x) own = fmax(own, sv_abs(v[e]));
        top[threadIdx.x] = own;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (unsigned i = 1; i < blockDim.x; ++i) own = fmax(own, top[i]);
            top[0] = own;
        }
        __syncthreads();
        double low = floor * top[0];
        for (ULL e = threadIdx.x; e < n; e += blockDim.x) {
            float2 z = v[e];
            double d = fmax(sv_abs(z), low);
            v[e] = d > 0.0 ? make_float2((float)(z.x / d), (float)(z.y / d)) : make_float2(0.f, 0.f);
        }
        __syncthreads();
    }
}

// Real (0), real and not negative (1), Re(x conj p) p (2), |x| p (3), x / |x| (4), 1 / sqrt(Re x) (5), Re(x conj p) (6), arg x (7).
extern "C" __global__ void sp_project(const float2* p, float2* x, unsigned set,
                                      unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) {
        float2 v = x[it * n + e];
        float2 q = p ? p[it * n + e] : make_float2(0.f, 0.f);
        float2 out;
        if (set == 0) {
            out = make_float2(v.x, 0.f);
        } else if (set == 1) {
            out = make_float2(v.x < 0.f ? 0.f : v.x, 0.f);
        } else if (set == 2) {
            float d = v.x * q.x + v.y * q.y;
            out = make_float2(q.x * d, q.y * d);
        } else if (set == 6) {
            out = make_float2(v.x * q.x + v.y * q.y, 0.f);
        } else if (set == 7) {
            out = make_float2((float)atan2((double)v.y, (double)v.x), 0.f);
        } else if (set == 5) {
            out = make_float2(v.x > 0.f ? sqrtf(1.f / v.x) : 0.f, 0.f);
        } else {
            double m = sv_abs(v);
            if (set == 3) {
                out = make_float2(q.x * (float)m, q.y * (float)m);
            } else {
                out = m > 0.0 ? make_float2((float)(v.x / m), (float)(v.y / m))
                              : make_float2(1.f, 0.f);
            }
        }
        x[it * n + e] = out;
    }
}

// The weight of each pixel's k-space line, from the sampled run of its line mask through the
// centre: 0 the Hann window of the symmetric band, 1 the homodyne ramp.
extern "C" __global__ void sp_lines(const float* mask, float* out, unsigned h, unsigned w,
                                    unsigned along_h, unsigned kind, unsigned planes) {
    ULL e = SV_E;
    unsigned plane = h * w;
    if (e >= plane) return;
    unsigned n = along_h ? h : w, stride = along_h ? w : 1;
    unsigned j = along_h ? (unsigned)e / w : (unsigned)e % w;
    int c = (int)(n / 2);
    SV_ITEMS(it, planes) {
        const float* m = mask + (ULL)it * plane;
        int lo = 0, hi = 0;
        while (c - 1 - lo >= 0 && m[(c - 1 - lo) * stride] != 0.f) ++lo;
        while (c + 1 + hi < (int)n && m[(c + 1 + hi) * stride] != 0.f) ++hi;
        int half = lo < hi ? lo : hi;
        double sign = hi >= lo ? 1.0 : -1.0, edge = half + 1, k = (double)j - c;
        float v = 0.f;
        if (kind == 0) {
            if (fabs(k) <= half) v = (float)(0.5 + 0.5 * cos(3.14159265358979323846 * k / edge));
        } else if (m[j * stride] != 0.f && j == 0 && n % 2 == 0) {
            v = 1.f;  // k = -n / 2 is its own mirror: counted once.
        } else if (m[j * stride] != 0.f) {
            v = (float)fmin(fmax(1.0 + sign * k / edge, 0.0), 2.0);
        }
        out[(ULL)it * plane + e] = v;
    }
}

// out += k D^H D x, D the two forward differences: each axis adds x_i - x_j over the neighbours j
// the boundary gives i.
extern "C" __global__ void sp_laplacian(const double* as, double ak, const float2* x, float2* out,
                                        unsigned h, unsigned w, unsigned neu,
                                        unsigned long long m, unsigned items) {
    ULL e = SV_E;
    if (e >= m) return;
    unsigned plane = (unsigned)(e % ((ULL)h * w));
    unsigned row = plane / w, col = plane % w;
    ULL base = e - plane;
    bool up = !neu || row > 0, down = !neu || row + 1 < h;
    bool left = !neu || col > 0, right = !neu || col + 1 < w;
    ULL north = base + (ULL)(row == 0 ? h - 1 : row - 1) * w + col;
    ULL south = base + (ULL)(row + 1 == h ? 0 : row + 1) * w + col;
    ULL west = base + (ULL)row * w + (col == 0 ? w - 1 : col - 1);
    ULL east = base + (ULL)row * w + (col + 1 == w ? 0 : col + 1);
    SV_ITEMS(it, items) {
        const float2* u = x + it * m;
        float2 c = u[e], sum = make_float2(0.f, 0.f);
        float k = (float)sv_coef(as, ak, it);
        if (up) { float2 z = u[north]; sum.x += c.x - z.x; sum.y += c.y - z.y; }
        if (down) { float2 z = u[south]; sum.x += c.x - z.x; sum.y += c.y - z.y; }
        if (left) { float2 z = u[west]; sum.x += c.x - z.x; sum.y += c.y - z.y; }
        if (right) { float2 z = u[east]; sum.x += c.x - z.x; sum.y += c.y - z.y; }
        float2* o = out + it * m + e;
        *o = make_float2(o->x + k * sum.x, o->y + k * sum.y);
    }
}
