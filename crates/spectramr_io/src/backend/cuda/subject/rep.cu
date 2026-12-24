// ComplementaryRepMasking, cartesian_1d, on the device (transforms/project/rep_masking.rs,
// rep_draw.rs, masks/rep.rs). Element kinds: 0 integer, 1 real float, 2 complex float, 3 float16,
// 4 bfloat16; `es` is the element (or complex part) size in bytes. Products follow
// CoilElem::times: x * {0, 1}, a complex as (re m - im 0, re 0 + im m), halves through float32.

__device__ __forceinline__ bool rp_nonzero(const unsigned char* x, unsigned long long e,
                                           unsigned int kind, unsigned int es) {
    if (kind == 2) {
        if (es == 4) {
            float re = ((const float*)x)[2 * e], im = ((const float*)x)[2 * e + 1];
            return sqrt_sum_sq(re, im) > 0.0f;
        }
        double re = ((const double*)x)[2 * e], im = ((const double*)x)[2 * e + 1];
        return __dsqrt_rn(__dadd_rn(__dmul_rn(re, re), __dmul_rn(im, im))) > 0.0;
    }
    if (kind == 1) return es == 4 ? fabsf(((const float*)x)[e]) > 0.0f : fabs(((const double*)x)[e]) > 0.0;
    if (kind == 3) return fabsf(h2f(((const unsigned short*)x)[e])) > 0.0f;
    if (kind == 4) return fabsf(__uint_as_float((unsigned int)((const unsigned short*)x)[e] << 16)) > 0.0f;
    switch (es) {
        case 1: return x[e] != 0;
        case 2: return ((const unsigned short*)x)[e] != 0;
        case 4: return ((const unsigned int*)x)[e] != 0;
        default: return ((const unsigned long long*)x)[e] != 0;
    }
}

// Column support flags (B, S, W) of x (B, C, H, W, S): one thread per element.
extern "C" __global__ void rp_support(const unsigned char* x, unsigned int* flags,
                                      unsigned long long n, unsigned int kind, unsigned int es,
                                      unsigned int h, unsigned int w, unsigned int s, unsigned int c) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n || !rp_nonzero(x, e, kind, es)) return;
    unsigned long long ws = (unsigned long long)w * s, b = e / ((unsigned long long)c * h * ws);
    unsigned int col = (unsigned int)((e / s) % w), sl = (unsigned int)(e % s);
    unsigned int* f = flags + (b * s + sl) * w + col;
    if (*(volatile unsigned int*)f == 0) atomicOr(f, 1u);
}

// One thread per (item, slice): the line pair (masks::rep::pair_1d) from the native perms.
// Scratch per slot: 3 W u32. m1/m2 (B, S, W) bytes; `ach` the achieved R per slot.
extern "C" __global__ void rp_draw(const unsigned int* flags, const u64* keys, unsigned char* m1,
                                   unsigned char* m2, double* ach, int* st, u32* scratch,
                                   unsigned int nb, unsigned int s, unsigned int w, double r,
                                   unsigned int mode, unsigned int lo, unsigned int hi) {
    unsigned int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= nb * s) return;
    const unsigned int* sup = flags + (u64)slot * w;
    unsigned char *a = m1 + (u64)slot * w, *b = m2 + (u64)slot * w;
    u32 *p = scratch + (u64)slot * 3 * w, *cand = p + w, *q = cand + w;
    u32 n_sup = 0, n_acs = 0, nc = 0;
    for (u32 i = 0; i < w; ++i) {
        bool on = sup[i] != 0, acs = on && i >= lo && i < hi;
        n_sup += on; n_acs += acs;
        a[i] = acs; b[i] = acs;
        if (on && !acs) cand[nc++] = i;
    }
    long long extra = __double2ll_rn(__ddiv_rn((double)n_sup, r)) - (long long)n_acs;
    if (extra <= 0) {
        st[slot] = 1;
        ach[slot] = 0.0;
        return;
    }
    st[slot] = 0;
    // pick() takes perm[..min(k, len)]: a budget above the candidates takes them all.
    u32 k1 = extra < (long long)nc ? (u32)extra : nc;
    draw_perm(keys[2 * slot], 0, p, nc);
    for (u32 i = 0; i < k1; ++i) a[cand[p[i]]] = 1;
    if (mode == 0) {  // independent: a second draw of the same budget
        draw_perm(keys[2 * slot + 1], 0, p, nc);
        for (u32 i = 0; i < k1; ++i) b[cand[p[i]]] = 1;
    } else if (mode == 1) {
        for (u32 i = 0; i < w; ++i) b[i] = a[i];
    } else if (mode == 2) {
        for (u32 i = 0; i < w; ++i) b[i] = sup[i] != 0;
    } else {  // complementary: the calibration plus the supported lines M1 lacks
        u32 nr = 0;
        for (u32 i = 0; i < w; ++i) if (sup[i] != 0 && !a[i]) q[nr++] = i;
        if (r > 2.0) {
            draw_perm(keys[2 * slot + 1], 0, p, nr);
            for (u32 i = 0; i < (k1 < nr ? k1 : nr); ++i) b[q[p[i]]] = 1;
        } else {
            for (u32 i = 0; i < nr; ++i) b[q[i]] = 1;
        }
    }
    for (u32 i = 0; i < w; ++i) b[i] |= sup[i] == 0;
    ach[slot] = __ddiv_rn((double)n_sup, (double)(n_acs + k1));
}

// One thread per (item, slice): the equispaced pair (masks::rep::pair_lattice). `lattice` (W,) is
// the host's lines on a fully acquired axis; M1 is it inside the slice's supported lines, which
// must be contiguous and hold the band [lo, hi) (statuses 6, 7, 8: none, a gap, the band). With
// pf > 0, M1 is cut to masks::lines::partial_fourier_lines, which must hold the centre line and the
// band (status 10).
extern "C" __global__ void rp_lattice(const unsigned int* flags, const u64* keys,
                                      const unsigned char* lattice, unsigned char* m1,
                                      unsigned char* m2, double* ach, int* st, u32* scratch,
                                      unsigned int slots, unsigned int w, unsigned int thin,
                                      unsigned int mode, unsigned int lo, unsigned int hi,
                                      double pf, unsigned int upper) {
    unsigned int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= slots) return;
    const unsigned int* sup = flags + (u64)slot * w;
    unsigned char *a = m1 + (u64)slot * w, *b = m2 + (u64)slot * w;
    u32 *p = scratch + (u64)slot * 3 * w, *q = p + w;
    u32 n_sup = 0, n1 = 0, nr = 0, budget = 0, first = w, end = 0;
    for (u32 i = 0; i < w; ++i) {
        if (sup[i] == 0) continue;
        ++n_sup;
        if (first == w) first = i;
        end = i + 1;
    }
    u32 from = 0, to = w, dc = w / 2;
    bool cut = false;
    if (pf > 0.0) {
        cut = first > dc || end <= dc;
        if (!cut) {
            u32 k = (u32)__double2ll_rn(__dmul_rn((double)(end - first), pf));
            u32 half = upper ? end - dc : dc + 1 - first;
            if (k < half) k = half;
            from = upper ? end - k : first;
            to = from + k;
            cut = lo < hi && (lo < from || hi > to);
        }
    }
    for (u32 i = 0; i < w; ++i) {
        bool on = sup[i] != 0, band = i >= lo && i < hi;
        a[i] = on && lattice[i] && i >= from && i < to;
        b[i] = mode == 1 ? a[i] : mode == 2 ? on : (on && band);
        n1 += a[i];
        budget += a[i] && !band;
        if (on && !a[i]) q[nr++] = i;
    }
    int code = 0;
    if (n_sup == 0) code = 6;
    else if (n_sup != end - first) code = 7;
    else if (lo < hi && (lo < first || hi > end)) code = 8;
    else if (cut) code = 10;
    else if (n1 == 0) code = 9;
    st[slot] = code;
    ach[slot] = code ? 0.0 : __ddiv_rn((double)n_sup, (double)n1);
    if (code) return;
    if (mode == 3) {  // complementary: the band plus the supported lines M1 lacks
        if (thin) draw_perm(keys[2 * slot + 1], 0, p, nr);
        u32 k = thin && budget < nr ? budget : nr;
        for (u32 i = 0; i < k; ++i) b[q[thin ? p[i] : i]] = 1;
    }
    for (u32 i = 0; i < w; ++i) b[i] |= sup[i] == 0;
}

// Per item: the mean achieved R over slices in slice order, and the first failing status.
extern "C" __global__ void rp_mean(const double* ach, const int* sst, float* out, int* st,
                                   unsigned int nb, unsigned int s) {
    unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    double sum = 0.0;
    int code = 0;
    for (unsigned int k = 0; k < s; ++k) {
        sum = __dadd_rn(sum, ach[(u64)b * s + k]);
        if (code == 0) code = sst[(u64)b * s + k];
    }
    out[b] = (float)__ddiv_rn(sum, (double)s);
    st[b] = code;
}

// out = x * M1 and its copy `meas` (may be 0), x (B, C, H, W, S) of kind/es.
extern "C" __global__ void rp_apply(const unsigned char* x, unsigned char* out, unsigned char* meas,
                                    const unsigned char* m1, unsigned long long n,
                                    unsigned int kind, unsigned int es, unsigned int h,
                                    unsigned int w, unsigned int s, unsigned int c,
                                    unsigned int planar) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long b = e / ((unsigned long long)c * h * w * s);
    unsigned long long row = planar ? (e / ((unsigned long long)w * s)) % h : 0;
    bool keep = m1[((b * s + e % s) * (planar ? h : 1) + row) * w + (e / s) % w] != 0;
    if (kind == 2 && es == 4) {
        float re = ((const float*)x)[2 * e], im = ((const float*)x)[2 * e + 1], k = keep ? 1.0f : 0.0f;
        float2 v = make_float2(__fsub_rn(__fmul_rn(re, k), __fmul_rn(im, 0.0f)),
                               __fadd_rn(__fmul_rn(re, 0.0f), __fmul_rn(im, k)));
        v = rt_canon(v);
        ((float2*)out)[e] = v;
        if (meas) ((float2*)meas)[e] = v;
    } else if (kind == 2) {
        double re = ((const double*)x)[2 * e], im = ((const double*)x)[2 * e + 1], k = keep ? 1.0 : 0.0;
        double2 v = make_double2(__dsub_rn(__dmul_rn(re, k), __dmul_rn(im, 0.0)),
                                 __dadd_rn(__dmul_rn(re, 0.0), __dmul_rn(im, k)));
        v = rt_canon(v);
        ((double2*)out)[e] = v;
        if (meas) ((double2*)meas)[e] = v;
    } else if (kind == 1 && es == 4) {
        float v = rt_canon(__fmul_rn(((const float*)x)[e], keep ? 1.0f : 0.0f));
        ((float*)out)[e] = v;
        if (meas) ((float*)meas)[e] = v;
    } else if (kind == 1) {
        double v = rt_canon(__dmul_rn(((const double*)x)[e], keep ? 1.0 : 0.0));
        ((double*)out)[e] = v;
        if (meas) ((double*)meas)[e] = v;
    } else if (kind >= 3) {
        unsigned short v = ((const unsigned short*)x)[e];
        if (!keep) {
            float f = kind == 3 ? h2f(v) : __uint_as_float((unsigned int)v << 16);
            float z = __fmul_rn(f, 0.0f);
            v = kind == 3 ? f2h(z) : (z != z ? 0x7fc0u : (unsigned short)(__float_as_uint(z) >> 16));
        }
        v = kind == 3 ? rt_canon_f16(v) : rt_canon_bf16(v);
        ((unsigned short*)out)[e] = v;
        if (meas) ((unsigned short*)meas)[e] = v;
    } else {
        for (unsigned int k = 0; k < es; ++k) {
            unsigned char v = keep ? x[e * es + k] : 0;
            out[e * es + k] = v;
            if (meas) meas[e * es + k] = v;
        }
    }
}

// mask, loss_mask and support_mask (B, 1, H, W, S) float32; M1 and M2 are (B, S, W) lines, or
// (B, S, H, W) planes when `planar`.
extern "C" __global__ void rp_masks(const unsigned char* m1, const unsigned char* m2,
                                    const unsigned int* flags, float* mask, float* loss,
                                    float* supm, unsigned long long n, unsigned int h,
                                    unsigned int w, unsigned int s, unsigned int planar) {
    unsigned long long e = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long b = e / ((unsigned long long)h * w * s);
    unsigned long long k = (b * s + e % s) * w + (e / s) % w;
    unsigned long long row = planar ? (e / ((unsigned long long)w * s)) % h : 0;
    unsigned long long p = planar ? ((b * s + e % s) * h + row) * w + (e / s) % w : k;
    mask[e] = m1[p] ? 1.0f : 0.0f;
    loss[e] = m2[p] ? 1.0f : 0.0f;
    supm[e] = flags[k] ? 1.0f : 0.0f;
}
