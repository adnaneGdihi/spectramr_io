// sa_prepare where the train is one matrix: a block of threads per cell, its matrices in shared memory. The
// products of small matrices then no longer wait for device memory. Every value is computed by the
// operations of saturation.cu.

// Shared values: the full matrices, two reduced ones that are kept and the state. A block may hold 48 KiB.
#define SA_SLOTS(S) ((S) < 8 ? 8 : 7)
#define SA_FULL(S) (3 * (S) + 5)
#define SA_REDUCED(S) ((S) + 3)
#define SA_SHARED(S) (SA_SLOTS(S) * SA_FULL(S) * SA_FULL(S) + 2 * SA_REDUCED(S) * SA_REDUCED(S) + SA_REDUCED(S))

struct SaTeam {
    sa_u32 me;
    double* rows;  // a value per row, in slot 5 of the full matrices while that is free
};

__device__ __forceinline__ SaMat sa_slot(double* arena, sa_u32 k, sa_u32 n) {
    SaMat m = {arena + (size_t)k * n * n, n, 1};
    return m;
}

// o = a b; o is neither. A thread has a tile of two rows by two columns.
__device__ __forceinline__ void sa_team_mul(const SaTeam& t, double* o, const double* a,
                                            const double* b, sa_u32 n) {
    __syncthreads();
    sa_u32 wide = (n + 1) / 2;
    if (t.me < wide * wide) {
        sa_u32 i = 2 * (t.me / wide), j = 2 * (t.me % wide);
        sa_u32 i1 = i + 1 < n ? i + 1 : i, j1 = j + 1 < n ? j + 1 : j;
        double s00 = 0.0, s01 = 0.0, s10 = 0.0, s11 = 0.0;
        for (sa_u32 k = 0; k < n; ++k) {
            double u0 = a[i * n + k], u1 = a[i1 * n + k], v0 = b[k * n + j], v1 = b[k * n + j1];
            s00 += u0 * v0;
            s01 += u0 * v1;
            s10 += u1 * v0;
            s11 += u1 * v1;
        }
        // At an odd edge both sums are the same value.
        o[i * n + j] = s00;
        o[i * n + j1] = s01;
        o[i1 * n + j] = s10;
        o[i1 * n + j1] = s11;
    }
    __syncthreads();
}

template <int T>
__device__ __forceinline__ void sa_team_zero(const SaTeam& t, double* a, sa_u32 n) {
    for (sa_u32 i = t.me; i < n * n; i += T) a[i] = 0.0;
    __syncthreads();
}

template <int T>
__device__ __forceinline__ void sa_team_copy(const SaTeam& t, double* o, const double* a, sa_u32 n) {
    __syncthreads();
    for (sa_u32 i = t.me; i < n * n; i += T) o[i] = a[i];
    __syncthreads();
}

// sa_poly on slots 0, 1 and 2.
template <int T>
__device__ __forceinline__ void sa_team_poly(const SaTeam& t, double* o, const double* e, double x,
                                             double y, double c2, double c3, double c4,
                                             const double* m, sa_u32 n) {
    sa_u32 z = n * n;
    for (sa_u32 i = t.me; i < z; i += T)
        o[i] = x * e[i] + c2 * e[z + i] + c3 * e[2 * z + i] + c4 * m[i] +
               (i % (n + 1) == 0 ? y : 0.0);
    __syncthreads();
}

// sa_exp of slot 0 of `e`; the result is in the returned slot, 4 or 5. Slots 0 to 5 are overwritten.
template <int T>
__device__ sa_u32 sa_team_exp(const SaTeam& t, double* e, sa_u32 n, double time) {
    sa_u32 z = n * n;
    __syncthreads();
    if (t.me < n) {
        double s = 0.0;
        for (sa_u32 j = 0; j < n; ++j) s += fabs(e[t.me * n + j]);
        t.rows[t.me] = s;
    }
    __syncthreads();
    double norm = 0.0;
    for (sa_u32 i = 0; i < n; ++i) norm = t.rows[i] > norm ? t.rows[i] : norm;
    int squarings = 0;
    double scale = time;
    while (norm * scale > 0.5) { scale *= 0.5; ++squarings; }
    __syncthreads();
    for (sa_u32 i = t.me; i < z; i += T) e[i] *= scale;
    double c[13];
    c[0] = 1.0;
    for (int k = 1; k < 13; ++k) c[k] = c[k - 1] / k;
    sa_team_mul(t, e + z, e, e, n);
    sa_team_mul(t, e + 2 * z, e + z, e, n);
    sa_team_mul(t, e + 3 * z, e + z, e + z, n);
    sa_team_poly<T>(t, e + 4 * z, e, c[9], c[8], c[10], c[11], c[12], e + 3 * z, n);
    sa_team_mul(t, e + 5 * z, e + 4 * z, e + 3 * z, n);
    sa_team_poly<T>(t, e + 5 * z, e, c[5], c[4], c[6], c[7], 1.0, e + 5 * z, n);
    sa_team_mul(t, e + 4 * z, e + 5 * z, e + 3 * z, n);
    sa_team_poly<T>(t, e + 4 * z, e, c[1], c[0], c[2], c[3], 1.0, e + 4 * z, n);
    sa_u32 now = 4;
    for (int k = 0; k < squarings; ++k) {
        sa_team_mul(t, e + (9 - now) * z, e + now * z, e + now * z, n);
        now = 9 - now;
    }
    return now;
}

// before x of saturation.cu, y a scratch.
__device__ void sa_turned(const double* recovery, double turn, double* x, double* y, sa_u32 m) {
    for (sa_u32 i = 0; i < m; ++i) {
        y[i] = 0.0;
        for (sa_u32 j = 0; j < m; ++j) {
            double b = j + 2 < m ? recovery[i * m + j] * turn : recovery[i * m + j];
            y[i] += b * x[j];
        }
    }
    for (sa_u32 i = 0; i < m; ++i) x[i] = y[i];
}

// x = m x.
__device__ __forceinline__ void sa_team_on(const SaTeam& t, const double* m, double* x, sa_u32 n) {
    __syncthreads();
    if (t.me < n) {
        double s = 0.0;
        for (sa_u32 j = 0; j < n; ++j) s += m[t.me * n + j] * x[j];
        t.rows[t.me] = s;
    }
    __syncthreads();
    if (t.me < n) x[t.me] = t.rows[t.me];
    __syncthreads();
}

// sa_train; the reduced map goes into the returned place of the arena `f`. Slot 6 holds the product of a
// pulse and slot 7 the mirrored half, for which eight solutes leave no room: they take every step.
template <int S, int T>
__device__ double* sa_team_train(const SaTeam& t, const SaCell& c, const double* head,
                                 const double* pulse, const double* image, double* f, sa_u32 m) {
    sa_u32 n = 3 * (m - 3) + 5, z = n * n;
    if (image[1] == 0.0) {
        sa_team_zero<T>(t, f, m);
        if (t.me == 0) sa_free_in(c, sa_slot(f, 0, m));
        return f + sa_team_exp<T>(t, f, m, head[12]) * m * m;
    }
    double offset = image[0] * SA_GAMMA * head[6];
    bool mirrored = head[15] != 0.0 && SA_SLOTS(S) > 7;
    sa_u32 steps = (sa_u32)head[2], left = (sa_u32)head[5] - 1, half = steps / 2, p = 0;
    sa_u32 own = mirrored ? half + steps % 2 : steps;
    for (sa_u32 k = 0; k < own; ++k) {
        sa_team_zero<T>(t, f, n);
        if (t.me == 0) sa_driven_in(c, sa_slot(f, 0, n), offset, image[1] * pulse[k]);
        p = sa_team_exp<T>(t, f, n, head[8]);
        if (steps == 1) break;
        if (k == 0) {
            sa_team_copy<T>(t, f + 6 * z, f + p * z, n);
            if (mirrored) sa_team_copy<T>(t, f + 7 * z, f + p * z, n);
        } else {
            sa_team_mul(t, f, f + p * z, f + 6 * z, n);
            sa_team_copy<T>(t, f + 6 * z, f, n);
            if (mirrored && k < half) {
                sa_team_mul(t, f, f + 7 * z, f + p * z, n);
                sa_team_copy<T>(t, f + 7 * z, f, n);
            }
        }
        p = 6;
    }
    if (mirrored) {
        sa_team_mul(t, f, f + 7 * z, f + 6 * z, n);
        p = 0;
    }
    if (left > 0) {
        // Pulses that follow at once need no matrix of the gap: it is the identity.
        sa_u32 base = p;
        if (head[9] != 0.0) {
            if (p != 6) sa_team_copy<T>(t, f + 6 * z, f + p * z, n);
            sa_team_zero<T>(t, f, n);
            if (t.me == 0) sa_driven_in(c, sa_slot(f, 0, n), offset, 0.0);
            sa_u32 gap = sa_team_exp<T>(t, f, n, head[9]);
            p = 6;
            base = 0;
            sa_team_mul(t, f, f + gap * z, f + p * z, n);
        }
        for (;;) {
            // One of four slots that is neither p nor base.
            sa_u32 spare = 0;
            while (spare == p || spare == base) ++spare;
            if (left & 1) {
                sa_team_mul(t, f + spare * z, f + p * z, f + base * z, n);
                p = spare;
            }
            left >>= 1;
            if (left == 0) break;
            spare = 0;
            while (spare == p || spare == base) ++spare;
            sa_team_mul(t, f + spare * z, f + base * z, f + base * z, n);
            base = spare;
        }
    }
    sa_u32 s = m - 3, place = p == 0 ? 1 : 0;
    double *from = f + p * z, *o = f + place * z;
    for (sa_u32 k = t.me; k < m * m; k += T) {
        sa_u32 i = k / m, j = k % m;
        o[k] = from[(i <= s ? 3 * i + 2 : 2 * s + 2 + i) * n + (j <= s ? 3 * j + 2 : 2 * s + 2 + j)];
    }
    __syncthreads();
    return o;
}

template <int S, int T>
__device__ __forceinline__ void sa_team(const double* head, const float* const* maps,
                                        const float* pools, float* out, int* status, sa_u32 ncell) {
    __shared__ double held[SA_SHARED(S)];
    __shared__ int flag;
    sa_u32 cell = blockIdx.x, images = (sa_u32)head[1], s = (sa_u32)head[0], m = s + 3, n = 3 * s + 5;
    if (cell >= ncell) return;
    const double *image = head + SA_HEAD + 3 * s, *pulse = image + 3 * images;
    SaTeam t = {threadIdx.x, held + 5 * n * n};
    double *f = held, *delay = held + SA_SLOTS(S) * n * n, *recovery = delay + m * m, *x = recovery + m * m;
    // Behind the places a train is left in: slots 0 and 1 of the full or 4 and 5 of the reduced matrices.
    sa_u32 behind = 2 * n * n > 6 * m * m ? 2 * n * n : 6 * m * m;
    double *ready = f + behind, *before = ready + m * m, *cycle = before + m * m;
    const float pd = maps[2][cell];
    SaCell c;
    c.table = pulse + (sa_u32)head[2];
    if (t.me == 0) {
        flag = sa_cell(c, head, head, maps, pools, cell, ncell);
        if (flag) atomicOr(status, flag);
    }
    __syncthreads();
    if (flag || pd == 0.0f) {
        for (sa_u32 e = t.me; e < images; e += T) out[(size_t)e * ncell + cell] = 1.0f;
        return;
    }
    for (int k = 0; k < 2; ++k) {
        sa_team_zero<T>(t, f, m);
        if (t.me == 0) sa_free_in(c, sa_slot(f, 0, m));
        sa_u32 at = sa_team_exp<T>(t, f, m, head[10 + k]);
        sa_team_copy<T>(t, k == 0 ? delay : recovery, f + at * m * m, m);
    }
    if (t.me == 0) {
        x[0] = x[m - 1] = 1.0;
        for (sa_u32 k = 0; k <= s; ++k) x[k + 1] = c.ratio[k];
    }
    __syncthreads();
    bool steady = head[4] != 0.0;
    double e1 = exp(-head[13] * 1e3 / (double)maps[0][cell]), reference = 1.0, turn = 1.0;
    for (sa_u32 e = 0; e < images; ++e) {
        // Still the excitation of the image before: the water and the solutes turn, then recover.
        if (!steady && e > 0) {
            if (t.me == 0) sa_turned(recovery, turn, x, t.rows, m);
            __syncthreads();
        }
        size_t place = sa_place(head, head, e);
        if (e == 0 || place != sa_place(head, head, e - 1)) {
            c.line_hz = (double)maps[4][place * ncell + cell] +
                        (double)maps[3][cell] * SA_GAMMA * head[6];
            c.b1 = maps[5][place * ncell + cell];
            turn = cos(head[14] * c.b1 * (SA_TAU / 360.0));
            if (steady) reference = (1.0 - e1) / (1.0 - turn * e1);
        }
        double* train = sa_team_train<S, T>(t, c, head, pulse, image + 3 * e, f, m);
        sa_team_mul(t, ready, delay, train, m);
        if (steady) {
            for (sa_u32 k = t.me; k < m * m; k += T)
                before[k] = k % m <= s ? recovery[k] * turn : recovery[k];
            sa_team_mul(t, cycle, ready, before, m);
            if (t.me == 0) sa_fixed(sa_slot(cycle, 0, m), x);
            __syncthreads();
        } else {
            sa_team_on(t, ready, x, m);
        }
        if (t.me == 0) out[(size_t)e * ncell + cell] = (float)(x[0] / reference);
    }
}

#define SA_TEAM_KERNEL(NAME, S, T)                                                                  \
    extern "C" __global__ void NAME(const double* spec, const float* t1_ms, const float* t2_ms,     \
                                    const float* pd, const float* ppm, const float* b0,             \
                                    const float* b1, const float* pools, float* out, int* status,   \
                                    sa_u32 ncell) {                                                 \
        const float* maps[6] = {t1_ms, t2_ms, pd, ppm, b0, b1};                                     \
        sa_team<S, T>(spec, maps, pools, out, status, ncell);                                       \
    }

SA_TEAM_KERNEL(sa_team_2, 2, 64)
SA_TEAM_KERNEL(sa_team_4, 4, 96)
SA_TEAM_KERNEL(sa_team_7, 7, 192)
SA_TEAM_KERNEL(sa_team_8, 8, 256)
