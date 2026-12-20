// The accelerator families on the device, bitwise `masks/family.rs` per (seed, index): a plan per
// item, the permutations and sort keys of its draws, a sort per plane and one block per plane
// that builds the mask. Arithmetic is the host's in the host's order (explicit-rounding
// intrinsics); the draws are `runtime/rng.cu`'s. Tables that need libm (the density weights) are
// the host's `Family::table`, uploaded once. A datum the host raises on lands in `status`.
#define FK_RANDOM 0
#define FK_LINEAR 1
#define FK_NESTED 2
#define FK_UNIFORM 3
#define FK_VD1D 4
#define FK_VD2D 5
#define FK_VD 6
#define FK_DNESTED 7
#define FK_DNESTED_LINES 8
#define FK_CAVA 9
#define FK_PF 10
#define FK_LOWPASS 11
#define FK_LEARNED 12
#define FK_TRAJ 13
#define FK_MULTI 14
#define FK_POISSON 15

// Plan row of one item (i64): n1 and n2 the lengths of its two permutations, K the count of
// ranked units to take, D the budget of the top-up, then the band (start, length) and a double.
#define PW 8
#define P_N1 0
#define P_N2 1
#define P_K 2
#define P_D 3
#define P_BLO 4
#define P_BLEN 5
#define P_F 6
#define P_ROWS 7

// status codes (Python's `masks_device.REASONS`)
#define S_STEP 1
#define S_SHORT 2
#define S_BAND 3
#define S_NEST 4
#define S_INDEX 5
#define S_COVER 6

#define PI_D 3.141592653589793

__device__ __forceinline__ i64 py_round(double x) { return (i64)rint(x); }

// `a[start:end]` of a length-n Python sequence (rules.rs::py_slice), as [lo, hi).
__device__ void py_slice(i64 start, i64 end, i64 n, i64* lo, i64* hi) {
    i64 s = start < 0 ? start + n : start, e = end < 0 ? end + n : end;
    s = imin(imax(s, 0), n);
    e = imin(imax(e, 0), n);
    *lo = s;
    *hi = imax(e, s);
}

// budget._apply_center_patch's box on an (h, w) plane (rules.rs::center_patch).
struct Patch { i64 sh, eh, sw, ew, cr, cc, count; int dc_out; };
__device__ Patch patch_of(i64 h, i64 w, double frac) {
    Patch p;
    p.cr = h / 2; p.cc = w / 2;
    double f = (frac != frac) ? 0.0 : (frac < 0.0 ? 0.0 : (frac > 0.5 ? 0.5 : frac));
    if (f <= 0.0) {
        p.sh = p.eh = p.sw = p.ew = 0;
        p.dc_out = 1;
        p.count = 1;
        return p;
    }
    double side = __dsqrt_rn(f);
    i64 ch = imin(imax(py_round(__dmul_rn((double)h, side)), 1), h);
    i64 cw = imin(imax(py_round(__dmul_rn((double)w, side)), 1), w);
    p.sh = (h - ch) / 2; p.sw = (w - cw) / 2;
    p.eh = imin(p.sh + ch, h); p.ew = imin(p.sw + cw, w);
    p.dc_out = !(p.cr >= p.sh && p.cr < p.eh && p.cc >= p.sw && p.cc < p.ew);
    p.count = (p.eh - p.sh) * (p.ew - p.sw) + p.dc_out;
    return p;
}
__device__ __forceinline__ bool in_patch(const Patch& p, i64 r, i64 c) {
    return (r >= p.sh && r < p.eh && c >= p.sw && c < p.ew) || (r == p.cr && c == p.cc);
}

// rules.rs::radius_grid at (r, c).
__device__ __forceinline__ float radius_at(i64 r, i64 c, i64 h, i64 w) {
    float y = __fsub_rn((float)r, (float)(h / 2)), x = __fsub_rn((float)c, (float)(w / 2));
    return __fsqrt_rn(__fadd_rn(__fmul_rn(y, y), __fmul_rn(x, x)));
}
// sqrt(max(total * core, 1) / pi): the radius of the ACS disc, as f64.
__device__ __forceinline__ double disc_radius(i64 total, double core) {
    return __dsqrt_rn(__ddiv_rn(fmax(__dmul_rn((double)total, core), 1.0), PI_D));
}

// ---- the plan: one thread per item ----
extern "C" __global__ void fm_plan(const i64* steps, const u64* indices, const double* tab, u32 nsteps,
                                   u32 kind, u32 rows, u32 h, u32 w, double s0, double s1, double s2,
                                   i64* plan, int* status, double* aux, u32 batch) {
    u32 b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    i64* P = plan + (u64)b * PW;
    for (int k = 0; k < PW; ++k) P[k] = 0;
    i64 t = steps[b];
    u64 idx = indices[b];
    int st = 0;
    if (t < 0 || t >= (i64)nsteps) {
        st = S_STEP;
        aux[2 * b] = (double)t; aux[2 * b + 1] = (double)nsteps;
    } else if (idx >= (1ull << 32)) {
        st = S_INDEX;
        aux[2 * b] = (double)idx;
    }
    if (st) { status[b] = st; return; }
    double f = tab[t], c = tab[nsteps + t];
    // `rows == 2` is multi_mask: lines along rows at even timesteps, columns at odd ones.
    bool rowsb = rows == 2 ? (t & 1) == 0 : rows != 0;
    P[P_ROWS] = rowsb;
    if (kind == FK_MULTI) kind = FK_UNIFORM;
    i64 H = h, W = w, total = H * W, n = rowsb ? H : W;
    if (kind == FK_RANDOM || kind == FK_VD) {
        P[P_K] = imin(imax(py_round(__dmul_rn((double)total, f)), 1), total);
    } else if (kind == FK_LINEAR) {
        Patch p = patch_of(H, W, s0);
        P[P_N1] = total - p.count;
        P[P_K] = imax(py_round(__dmul_rn((double)total, f)), 1) - p.count;
    } else if (kind == FK_NESTED) {
        Patch p = patch_of(H, W, s0);
        P[P_N1] = total;
        P[P_K] = imax(imin(py_round(__dmul_rn((double)total, f)), total), 1) - p.count;
    } else if (kind == FK_UNIFORM) {
        i64 k = imax(1, py_round(__dmul_rn((double)n, c)));
        i64 lo, hi;
        py_slice((n - k) >> 1, ((n - k) >> 1) + k, n, &lo, &hi);
        double eff = fmax(f, c);
        P[P_BLO] = lo; P[P_BLEN] = hi - lo;
        P[P_N1] = n - (hi - lo); P[P_N2] = n;
        P[P_K] = imax(py_round(__dmul_rn((double)n, eff)), 1) - (hi - lo);
        P[P_D] = imax(py_round(__dmul_rn((double)total, eff)), 1);
    } else if (kind == FK_VD1D) {
        double eff = fmax(f, c);
        i64 k = imax(1, py_round(__dmul_rn((double)n, s1)));
        i64 start = (n - k) >> 1;
        if (start < 0 || start + k > n) st = S_BAND;
        P[P_BLO] = start; P[P_BLEN] = k; P[P_N2] = n;
        P[P_K] = imax(py_round(__dmul_rn((double)n, eff)), 1);
        P[P_D] = imax(py_round(__dmul_rn((double)total, eff)), 1);
    } else if (kind == FK_VD2D) {
        i64 d = imax(py_round(__dmul_rn((double)total, fmax(f, s0))), 1);
        P[P_K] = d; P[P_D] = d; P[P_N2] = total;
    } else if (kind == FK_DNESTED || kind == FK_DNESTED_LINES) {
        i64 units = kind == FK_DNESTED ? total : n;
        P[P_K] = imax(py_round(__dmul_rn((double)units, f)), 1);
    } else if (kind == FK_CAVA) {
        Patch p = patch_of(H, W, s1);
        i64 d = imax(py_round(__dmul_rn((double)total, f)), 1);
        P[P_K] = d - p.count; P[P_D] = d; P[P_N2] = total;
    } else if (kind == FK_LOWPASS) {
        P[P_F] = __double_as_longlong(f);
    } else if (kind == FK_TRAJ) {
        // `c` is the prefix length the host resolved for this rung: inf for the identity, NaN when
        // the ordering cannot reach the rung.
        if (c != c) { st = S_COVER; aux[2 * b] = (double)t; }
        P[P_F] = __double_as_longlong(c);
    } else if (kind == FK_POISSON) {
        Patch p = patch_of(H, W, s1);
        i64 d = imax(py_round(__dmul_rn((double)total, f)), 1);
        P[P_K] = d - p.count; P[P_D] = d; P[P_N2] = total;
    }
    status[b] = st;
}

// ---- permutations: chain (b, slot) is stream `4 index + slot` of the seed ----
extern "C" __global__ void fm_perm(u64 seed, const u64* indices, const i64* plan, const int* status,
                                   u32* perm1, u32* perm2, u32 cap, u32 batch) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 2 * batch) return;
    u32 b = c >> 1, slot = c & 1;
    if (status[b]) return;
    u32 n = (u32)plan[(u64)b * PW + P_N1 + slot];
    u32* out = (slot ? perm2 : perm1) + (u64)b * cap;
    if (n) draw_perm(seed, indices[b] * 4 + slot, out, n);
}

// ---- sort keys of the families that rank units: ascending by (key, unit) ----
extern "C" __global__ void fm_keys(u64 seed, const u64* indices, const i64* plan, const int* status,
                                   const double* table, u32 kind, u32 rows, u32 h, u32 w, double s0,
                                   u64* keys, u32* vals, u32 pad, u32 batch) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= pad || b >= batch) return;
    i64 H = h, W = w, total = H * W, n = rows ? H : W;
    bool lines = kind == FK_VD1D || kind == FK_DNESTED_LINES;
    i64 units = lines ? n : total;
    u64 key = MAXKEY;
    u64 idx = indices[b];
    if (!status[b] && i < units) {
        const i64* P = plan + (u64)b * PW;
        i64 r = i / W, c = i % W;
        if (kind == FK_RANDOM || kind == FK_CAVA) {
            float u = uniform_f32((u32)seed, (u32)(seed >> 32), (idx << 32) + i), score;
            if (kind == FK_RANDOM) {
                double acs = disc_radius(total, s0);
                float bound = __double2float_rn(acs), denom = __double2float_rn(fmax(acs, 1e-8));
                float d = radius_at(r, c, H, W);
                score = d <= bound ? __fsub_rn(2.0f, __fmul_rn(0.5f, fminf(__fdiv_rn(d, denom), 1.0f))) : u;
            } else {
                score = __fadd_rn(__double2float_rn(table[i]), __fmul_rn(u, 1e-7f));
            }
            key = tkey32(-score);
        } else {
            bool core;
            float rad;
            if (kind == FK_VD1D) {
                core = i >= P[P_BLO] && i < P[P_BLO] + P[P_BLEN];
                rad = fabsf(__fsub_rn((float)i, (float)(n / 2)));
            } else if (kind == FK_VD2D) {
                core = in_patch(patch_of(H, W, s0), r, c);
                rad = radius_at(r, c, H, W);
            } else if (kind == FK_DNESTED_LINES) {
                rad = fabsf(__fsub_rn((float)i, (float)(n / 2)));
                core = rad <= __double2float_rn(__ddiv_rn(fmax(__dmul_rn((double)n, s0), 1.0), 2.0));
            } else {  // FK_VD, FK_DNESTED
                rad = radius_at(r, c, H, W);
                core = rad <= __double2float_rn(disc_radius(total, s0));
            }
            if (core) key = tkey32(rad);
            else if (table[i] > 0.0) key = tkey64(draw_weighted_key(seed, idx * 4, i, table[i]));
        }
    }
    keys[(u64)b * pad + i] = key;
    vals[(u64)b * pad + i] = i;
}

// ---- poisson_disk's master pattern: the dart throw of masks/poisson_disk.rs, one thread per plane
// (the throw is a sequence). Candidates are the stream's uniforms `index 2^32 + 2k` (y) and `+1`
// (x); the first `need` points outside the ACS patch land in `vals` in order, the rest of `keys`
// is MAXKEY so the CAVA take of fm_mask reads them unchanged. `occ` is a plane of u32 flags. ----
extern "C" __global__ void fm_dart(u64 seed, const u64* indices, const i64* plan, const int* status,
                                   u32 h, u32 w, double max_density, double cf, double min_radius,
                                   u64* keys, u32* vals, u32* occ, u32 pad, u32 batch) {
    u32 b = blockIdx.x;
    if (b >= batch) return;
    i64 H = h, W = w, total = H * W;
    u64* kb = keys + (u64)b * pad;
    u32* vb = vals + (u64)b * pad;
    u32* ob = occ + (u64)b * total;
    for (u32 i = threadIdx.x; i < pad; i += blockDim.x) { kb[i] = MAXKEY; vb[i] = i; }
    for (i64 i = threadIdx.x; i < total; i += blockDim.x) ob[i] = 0;
    __syncthreads();
    if (threadIdx.x != 0 || status[b]) return;
    const i64* P = plan + (u64)b * PW;
    i64 need = P[P_K];
    Patch p = patch_of(H, W, cf);
    i64 current = 0;
    if (cf > 0.0)
        for (i64 i = 0; i < total; ++i)
            if (in_patch(p, i / W, i % W)) { ob[i] = 1; ++current; }
    i64 target = (i64)__dmul_rn((double)total, max_density);
    i64 attempts = target * 10, r = (i64)min_radius, found = 0;
    u32 k0 = (u32)seed, k1 = (u32)(seed >> 32);
    u64 base = indices[b] << 32;
    for (i64 k = 0; current < target && k < attempts && found < need; ++k) {
        i64 y = imin((i64)floor(__dmul_rn((double)uniform_f32(k0, k1, base + 2 * k), (double)H)), H - 1);
        i64 x = imin((i64)floor(__dmul_rn((double)uniform_f32(k0, k1, base + 2 * k + 1), (double)W)), W - 1);
        bool free = true;
        for (i64 dy = -(r - 1); dy < r && free; ++dy) {
            i64 yy = y + dy;
            if (yy < 0 || yy >= H) continue;
            for (i64 dx = -(r - 1); dx < r; ++dx) {
                i64 xx = x + dx;
                if (dy * dy + dx * dx < r * r && xx >= 0 && xx < W && ob[yy * W + xx]) { free = false; break; }
            }
        }
        if (!free) continue;
        ob[y * W + x] = 1;
        ++current;
        if (!in_patch(p, y, x)) { kb[found] = (u64)found; vb[found] = (u32)(y * W + x); ++found; }
    }
}
