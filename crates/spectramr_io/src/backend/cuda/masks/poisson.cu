// Variable-density Poisson-disc masks on the device, bitwise the host's (masks/poisson/*.rs) per
// (seed, index): one thread replays one mask's exact sequence (dart throwing is sequential), so a
// batch parallelises over masks. The disc table is computed per kept bin, from the same integer
// arithmetic; the order and trim streams are kernels/philox.rs's SeqPhilox (counter block, stream, index).
typedef unsigned char u8;
#define PO_BISECT_SEED 0x5EED0FD15C00ull
#define PO_STEPS 14

struct SeqPhilox {
    u32 k0, k1, stream, idx_lo, idx_hi, block, buf[4], used;
    __device__ SeqPhilox(u64 seed, u32 s, u64 index)
        : k0((u32)seed), k1((u32)(seed >> 32)), stream(s), idx_lo((u32)index),
          idx_hi((u32)(index >> 32)), block(0), used(4) {}
    __device__ u32 next() {
        if (used == 4) {
            u32 c[4] = {block, stream, idx_lo, idx_hi};
            philox(c, k0, k1);
            for (int q = 0; q < 4; ++q) buf[q] = c[q];
            ++block;
            used = 0;
        }
        return buf[used++];
    }
    __device__ u32 below(u32 n) {  // Lemire, as SeqPhilox::below
        u32 t = (0u - n) % n;
        for (;;) {
            u64 m = (u64)next() * n;
            if ((u32)m >= t) return (u32)(m >> 32);
        }
    }
};

// quantised_radius at bin (y, x): the owner's float64 operations in order.
__device__ long long po_q(u32 y, u32 x, u32 h, u32 w, double radius, double slope) {
    double ky = __ddiv_rn(__dsub_rn((double)y, (double)(h / 2)), __dmul_rn((double)h, 0.5));
    double kx = __ddiv_rn(__dsub_rn((double)x, (double)(w / 2)), __dmul_rn((double)w, 0.5));
    double rho = fmin(__dsqrt_rn(__dadd_rn(__dmul_rn(ky, ky), __dmul_rn(kx, kx))), 1.0);
    return __double2ll_rn(__dmul_rn(__dmul_rn(4.0, radius), __dadd_rn(1.0, __dmul_rn(slope, rho))));
}

__device__ long long po_isqrt(long long v) {
    long long r = (long long)__dsqrt_rn((double)v);
    while (r * r > v) --r;
    while ((r + 1) * (r + 1) <= v) ++r;
    return r;
}

// poisson/sampler.rs::half_width: the largest hw with 16 (dy^2 + hw^2) < q^2, or -1.
__device__ long long po_half(long long q, long long dy) {
    long long room = q * q - 16 * dy * dy;
    return room <= 0 ? -1 : po_isqrt((room - 1) / 16);
}

// Block every bin inside the disc of the kept bin i (Geometry::saturate's inner loop).
__device__ void po_stamp(u8* blocked, u32 h, u32 w, u32 i, long long q) {
    long long row_cap = h > 0 ? h - 1 : 0, col_cap = w > 0 ? w - 1 : 0;
    long long reach = (q + 3) / 4 - 1;
    reach = reach < 0 ? 0 : (reach > row_cap ? row_cap : reach);
    long long y = i / w, x = i % w;
    for (long long dy = -reach; dy <= reach; ++dy) {
        long long hw = po_half(q, dy), yy = y + dy;
        if (hw > col_cap) hw = col_cap;
        if (hw < 0 || yy < 0 || yy >= (long long)h) continue;
        long long x0 = x - hw < 0 ? 0 : x - hw, x1 = x + hw > (long long)w - 1 ? (long long)w - 1 : x + hw;
        for (long long c = x0; c <= x1; ++c) blocked[yy * w + c] = 1;
    }
    blocked[i] = 1;
}

__device__ bool po_allowed(const u8* sup, const u8* cal, u32 i) { return sup[i] != 0 && cal[i] == 0; }

// One saturated set into `kept` (random sequential adsorption over the allowed bins in the order
// of SeqPhilox(seed, stream, index)); returns the number of allowed bins.
__device__ u32 po_saturate(const u8* sup, const u8* cal, u32 h, u32 w, double radius, double slope,
                           u64 seed, u32 stream, u64 index, u32* order, u8* blocked, u8* kept) {
    u32 n = 0, hw = h * w;
    for (u32 i = 0; i < hw; ++i) {
        bool a = po_allowed(sup, cal, i);
        blocked[i] = a ? 0 : 1;
        kept[i] = 0;
        if (a) order[n++] = i;
    }
    SeqPhilox g(seed, stream, index);
    for (u32 i = n; i-- > 1;) {
        u32 j = g.below(i + 1), v = order[i];
        order[i] = order[j];
        order[j] = v;
    }
    for (u32 t = 0; t < n; ++t) {
        u32 i = order[t];
        if (blocked[i]) continue;
        kept[i] = 1;
        po_stamp(blocked, h, w, i, po_q(i / w, i % w, h, w, radius, slope));
    }
    return n;
}

// bisect_radius: 14 halvings of [0, max(h, w)] on the fixed stream; `kept` is scratch.
__device__ double po_bisect(const u8* sup, const u8* cal, u32 h, u32 w, u32 need, double slope,
                            u32* order, u8* blocked, u8* kept) {
    double lo = 0.0, hi = (double)(h > w ? h : w);
    for (int s = 0; s < PO_STEPS; ++s) {
        double mid = __dmul_rn(0.5, __dadd_rn(lo, hi));
        po_saturate(sup, cal, h, w, mid, slope, PO_BISECT_SEED, 0, 0, order, blocked, kept);
        u32 k = 0;
        for (u32 i = 0; i < h * w; ++i) k += kept[i];
        if (k >= need) lo = mid; else hi = mid;
    }
    return lo;
}

// MaskProblem::draw: calib plus a saturated set on support & ~calib, trimmed (or topped up) to
// `count`. Status 0, or 1 calib outside support, 2 calib fills the budget, 3 budget over support.
// `order` and `picked` hold hw u32 each, `blocked` hw bytes; the mask goes to `out`.
__device__ int po_draw(const u8* sup, const u8* cal, u32 h, u32 w, u32 count, double radius,
                       double slope, u64 seed, u64 index, u8* out, u32* order, u32* picked,
                       u8* blocked, u32* topup) {
    u32 hw = h * w, n_cal = 0, n_sup = 0;
    for (u32 i = 0; i < hw; ++i) {
        if (cal[i] && !sup[i]) return 1;
        n_cal += cal[i] != 0;
        n_sup += sup[i] != 0;
    }
    if (count <= n_cal) return 2;
    if (count > n_sup) return 3;
    u32 need = count - n_cal;
    po_saturate(sup, cal, h, w, radius, slope, seed, 0, index, order, blocked, out);
    u32 np = 0, ns = 0, up = 0;
    for (u32 i = 0; i < hw; ++i)
        if (po_allowed(sup, cal, i) && out[i]) picked[np++] = i;
    SeqPhilox g(seed, 1, index);
    if (np < need) {
        for (u32 i = 0; i < hw; ++i)
            if (po_allowed(sup, cal, i) && !out[i]) order[ns++] = i;
        up = need - np;
        for (u32 i = 0; i < up; ++i) {
            u32 j = i + g.below(ns - i), v = order[i];
            order[i] = order[j];
            order[j] = v;
        }
        for (u32 i = 0; i < up; ++i) picked[np++] = order[i];
    } else {
        for (u32 i = 0; i < need; ++i) {
            u32 j = i + g.below(np - i), v = picked[i];
            picked[i] = picked[j];
            picked[j] = v;
        }
    }
    for (u32 i = 0; i < hw; ++i) out[i] = cal[i] != 0;
    for (u32 t = 0; t < need; ++t) out[picked[t]] = 1;
    *topup = up;
    return 0;
}

// u32 words of scratch one mask needs: order and picked (hw each) and the blocked bytes.
#define PO_WORDS(hw) (2u * (hw) + ((hw) + 3u) / 4u)

// One thread per mask: masks first_index + b for b < batch, sharing (support, calib) (h, w).
extern "C" __global__ void po_masks(const u8* sup, const u8* cal, u32 h, u32 w, u32 count,
                                    double radius, double slope, u64 seed, u64 first, u8* out,
                                    u32* scratch, int* status, u32* topups, u32 batch) {
    u32 b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    u32 hw = h * w;
    u32* order = scratch + (u64)b * PO_WORDS(hw);
    u32* picked = order + hw;
    u8* blocked = (u8*)(picked + hw);
    u32 up = 0;
    status[b] = po_draw(sup, cal, h, w, count, radius, slope, seed, first + b, out + (u64)b * hw,
                        order, picked, blocked, &up);
    topups[b] = up;
}

// The bisected radius of the allowed bins `sup & ~cal` for `need` kept bins (one thread).
extern "C" __global__ void po_radius(const u8* sup, const u8* cal, u32 h, u32 w, u32 need,
                                     double slope, u32* scratch, u8* kept, double* out) {
    if (blockIdx.x || threadIdx.x) return;
    u32 hw = h * w;
    out[0] = po_bisect(sup, cal, h, w, need, slope, scratch, (u8*)(scratch + hw), kept);
}
