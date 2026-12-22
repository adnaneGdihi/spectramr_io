// Gridding NUFFT kernels, compiled by NVRTC at run time; conventions are kernels/nufft's.
typedef unsigned int u32;
typedef unsigned long long u64;

#define SCAN_B 1024

// The window in float64 with explicit rounding, so no contraction moves the taps off the CPU's.
__device__ double i0_series(double x) {
    double q = __dmul_rn(__dmul_rn(0.25, x), x);
    double term = 1.0, sum = 1.0;
    for (int k = 1; k < 128; ++k) {
        double inv = __ddiv_rn(1.0, (double)(k * k));
        term = __dmul_rn(term, __dmul_rn(q, inv));
        sum = __dadd_rn(sum, term);
        if (term <= __dmul_rn(sum, 1e-17)) break;
    }
    return sum;
}

__device__ double window_at(double d, u32 j, double alpha, double inv_i0) {
    double r = __ddiv_rn(__dmul_rn(2.0, d), (double)j);
    double z = __dsub_rn(1.0, __dmul_rn(r, r));
    if (z < 0.0) return 0.0;
    return __dmul_rn(i0_series(__dmul_rn(alpha, __dsqrt_rn(z))), inv_i0);
}

__device__ bool taps1(float k, u32 big_k, u32 j, double alpha, double inv_i0, double bound,
                      float* w, u32* first_out) {
    double kv = (double)k;
    if (!isfinite(kv) || fabs(kv) > bound) return false;
    double u = __ddiv_rn(__dmul_rn(kv, (double)big_k), 6.283185307179586);
    double first = __dadd_rn(floor(__dsub_rn(u, (double)j / 2.0)), 1.0);
    for (u32 t = 0; t < j; ++t)
        w[t] = (float)window_at(__dsub_rn(u, __dadd_rn(first, (double)t)), j, alpha, inv_i0);
    long long f = (long long)first % (long long)big_k;
    *first_out = (u32)(f < 0 ? f + big_k : f);
    return true;
}

// Per sample: first cells, J weights per axis, cell count; a bad sample flags and gets NaN taps.
extern "C" __global__ void nufft_taps(const float* traj, u32 m, u32 k0, u32 k1, u32 j,
                                      double alpha, double inv_i0, double bound, u32* base,
                                      float* w0, float* w1, u32* counts, u32* flag) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    u32 r = 0, c = 0;
    bool ok = taps1(traj[s], k0, j, alpha, inv_i0, bound, w0 + (u64)s * j, &r);
    ok = taps1(traj[m + s], k1, j, alpha, inv_i0, bound, w1 + (u64)s * j, &c) && ok;
    if (!ok) {
        atomicAdd(flag, 1u);
        r = 0; c = 0;
        for (u32 t = 0; t < j; ++t) { w0[(u64)s * j + t] = nanf(""); w1[(u64)s * j + t] = nanf(""); }
    }
    base[2 * s] = r;
    base[2 * s + 1] = c;
    atomicAdd(&counts[r * k1 + c], 1u);
}

__device__ double kb_transform(double f, u32 j, double alpha, double inv_i0) {
    double pj = RT_PI_D * (double)j * f;
    double q = alpha * alpha - pj * pj;
    double ratio = 1.0;
    if (q > 1e-12) { double z = sqrt(q); ratio = sinh(z) / z; }
    else if (q < -1e-12) { double z = sqrt(-q); ratio = sin(z) / z; }
    return (double)j * ratio * inv_i0;
}

extern "C" __global__ void nufft_apod(u32 n0, u32 n1, u32 k0, u32 k1, u32 j, double alpha,
                                      double inv_i0, float* apod0, float* apod1) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n0) {
        apod0[i] = (float)(1.0 / kb_transform(((double)i - (double)(n0 / 2)) / k0, j, alpha, inv_i0));
    } else if (i < n0 + n1) {
        u32 q = i - n0;
        apod1[q] = (float)(1.0 / kb_transform(((double)q - (double)(n1 / 2)) / k1, j, alpha, inv_i0));
    }
}

// Exclusive scan of the cell counts: per block, then the block totals, then the offsets.
extern "C" __global__ void nufft_scan_block(u32* data, u32 n, u32* sums) {
    __shared__ u32 sh[SCAN_B];
    u32 i = blockIdx.x * SCAN_B + threadIdx.x;
    u32 v = i < n ? data[i] : 0;
    sh[threadIdx.x] = v;
    __syncthreads();
    for (u32 off = 1; off < SCAN_B; off <<= 1) {
        u32 add = threadIdx.x >= off ? sh[threadIdx.x - off] : 0;
        __syncthreads();
        sh[threadIdx.x] += add;
        __syncthreads();
    }
    if (i < n) data[i] = sh[threadIdx.x] - v;
    if (threadIdx.x == SCAN_B - 1) sums[blockIdx.x] = sh[threadIdx.x];
}

extern "C" __global__ void nufft_scan_sums(u32* sums, u32 nb, u32* data, u32 n, u32 m) {
    __shared__ u32 sh[SCAN_B];
    u32 v = threadIdx.x < nb ? sums[threadIdx.x] : 0;
    sh[threadIdx.x] = v;
    __syncthreads();
    for (u32 off = 1; off < SCAN_B; off <<= 1) {
        u32 add = threadIdx.x >= off ? sh[threadIdx.x - off] : 0;
        __syncthreads();
        sh[threadIdx.x] += add;
        __syncthreads();
    }
    if (threadIdx.x < nb) sums[threadIdx.x] = sh[threadIdx.x] - v;
    if (threadIdx.x == 0) data[n] = m;
}

extern "C" __global__ void nufft_scan_add(u32* data, u32 n, const u32* sums) {
    u32 i = blockIdx.x * SCAN_B + threadIdx.x;
    if (i < n) data[i] += sums[blockIdx.x];
}

// Bucket the samples by first cell, then sort each bucket by index so the order is fixed.
extern "C" __global__ void nufft_place(const u32* base, u32 m, u32 k1, const u32* start,
                                       u32* fill, u32* order) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    u32 key = base[2 * s] * k1 + base[2 * s + 1];
    order[start[key] + atomicAdd(&fill[key], 1u)] = s;
}

extern "C" __global__ void nufft_sort(const u32* start, u32 cells, u32* order) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cells) return;
    u32 lo = start[c], hi = start[c + 1];
    for (u32 a = lo + 1; a < hi; ++a) {
        u32 v = order[a], b = a;
        while (b > lo && order[b - 1] > v) { order[b] = order[b - 1]; --b; }
        order[b] = v;
    }
}

// Image (B, N0, N1) apodised and centred on the zeroed grid (B, K0, K1); one thread per cell.
extern "C" __global__ void nufft_pad(const float2* x, u32 n0, u32 n1, u32 k0, u32 k1,
                                     const float* apod0, const float* apod1, float2* grid) {
    u32 cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= k0 * k1) return;
    u64 item = blockIdx.y;
    u32 r = cell / k1, c = cell % k1;
    u32 i0 = (r + n0 / 2) % k0, i1 = (c + n1 / 2) % k1;
    float2 o = make_float2(0.f, 0.f);
    if (i0 < n0 && i1 < n1) {
        float s = apod0[i0] * apod1[i1];
        float2 v = x[item * n0 * n1 + (u64)i0 * n1 + i1];
        o = make_float2(v.x * s, v.y * s);
    }
    grid[item * k0 * k1 + cell] = o;
}

extern "C" __global__ void nufft_crop(const float2* grid, u32 n0, u32 n1, u32 k0, u32 k1,
                                      const float* apod0, const float* apod1, float2* x) {
    u32 p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n0 * n1) return;
    u64 item = blockIdx.y;
    u32 i0 = p / n1, i1 = p % n1;
    u32 r = (i0 + k0 - n0 / 2) % k0, c = (i1 + k1 - n1 / 2) % k1;
    float s = apod0[i0] * apod1[i1];
    float2 v = grid[item * k0 * k1 + (u64)r * k1 + c];
    x[item * n0 * n1 + p] = rt_canon(make_float2(v.x * s, v.y * s));
}

// Forward gather: one thread per (sample, item), summed in the CPU kernel's order.
extern "C" __global__ void nufft_interp(const float2* grid, u32 m, u32 k0, u32 k1, u32 j,
                                        const u32* base, const float* w0, const float* w1,
                                        float2* out) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    u64 item = blockIdx.y;
    const float2* g = grid + item * k0 * k1;
    const float *wr = w0 + (u64)s * j, *wc = w1 + (u64)s * j;
    u32 r = base[2 * s], c0 = base[2 * s + 1];
    const float2* row = g + (u64)r * k1;
    float ax = 0.f, ay = 0.f;
    for (u32 a = 0; a < j; ++a, row += k1) {
        const float2* cell = row + c0;
        float px = 0.f, py = 0.f;
        for (u32 b = 0, left = k1 - c0; b < j; ++b) {
            float wb = wc[b];
            float2 v = *cell++;
            px += v.x * wb; py += v.y * wb;
            if (--left == 0) cell = row;
        }
        float wa = wr[a];
        ax += px * wa; ay += py * wa;
        if (++r == k0) { r = 0; row = g - k1; }
    }
    out[item * m + s] = rt_canon(make_float2(ax, ay));
}

// Adjoint scatter with float atomics: the summation order, so the low bits, vary run to run.
extern "C" __global__ void nufft_spread_atomic(const float2* y, const float* weights, u32 m,
                                               u32 k0, u32 k1, u32 j, const u32* base,
                                               const float* w0, const float* w1, float2* grid) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= m) return;
    u64 item = blockIdx.y;
    float* g = (float*)(grid + item * k0 * k1);
    float2 v = y[item * m + s];
    if (weights) { v.x *= weights[s]; v.y *= weights[s]; }
    u32 r = base[2 * s], c0 = base[2 * s + 1];
    for (u32 a = 0; a < j; ++a) {
        float wa = w0[(u64)s * j + a];
        float vx = v.x * wa, vy = v.y * wa;
        u32 c = c0;
        for (u32 b = 0; b < j; ++b) {
            float wb = w1[(u64)s * j + b];
            u64 at = 2 * ((u64)r * k1 + c);
            atomicAdd(g + at, vx * wb);
            atomicAdd(g + at + 1, vy * wb);
            if (++c == k1) c = 0;
        }
        if (++r == k0) r = 0;
    }
}

// Deterministic scatter as a per-cell gather over the J x J buckets that reach it, in fixed order.
// `order` lists the samples by bucket, so the J buckets of one grid row are one run of it (two
// where the row wraps): a run costs two reads of `start`, however many of its buckets are empty.
extern "C" __global__ void nufft_spread_sorted(const float2* y, const float* weights, u32 m,
                                               u32 k0, u32 k1, u32 j, const u32* base,
                                               const float* w0, const float* w1, const u32* start,
                                               const u32* order, float2* grid) {
    u32 cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= k0 * k1) return;
    u64 item = blockIdx.y;
    const float2* yi = y + item * m;
    u32 r = cell / k1, c = cell % k1;
    u32 before = c < j - 1 ? j - 1 - c : 0;  // buckets left of column 0, at the row's end
    float ax = 0.f, ay = 0.f;
    for (u32 ta = 0; ta < j; ++ta) {
        u32 a = j - 1 - ta;
        u32 row = (r >= a ? r - a : r + k0 - a) * k1;
        for (u32 part = before ? 0 : 1; part < 2; ++part) {
            u32 lo = part ? row + c - (j - 1 - before) : row + k1 - before;
            u32 hi = part ? row + c + 1 : row + k1;
            for (u32 p = start[lo], end = start[hi]; p < end; ++p) {
                u32 s = order[p], first = base[2 * s + 1];
                u32 b = c >= first ? c - first : c + k1 - first;
                float2 v = yi[s];
                if (weights) { v.x *= weights[s]; v.y *= weights[s]; }
                float wa = w0[(u64)s * j + a], wb = w1[(u64)s * j + b];
                ax += (v.x * wa) * wb;
                ay += (v.y * wa) * wb;
            }
        }
    }
    grid[item * k0 * k1 + cell] = make_float2(ax, ay);
}
