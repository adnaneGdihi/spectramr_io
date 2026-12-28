// One period of the sequence engine: the pulse, what the readouts see and the routes to the next
// period's states. Follows sequence.cu in the module's source.

// (cos^2(a/2), sin^2(a/2), sin a) of the B1-scaled flip angle of every cell.
extern "C" __global__ void sq_coef(float4* coef, const float* b1, const int* at, u32 occupied,
                                   double flip) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= occupied) return;
    double s, c;
    sincos(flip * (double)b1[at[i]] * (TWO_PI_D / 360.0), &s, &c);
    coef[i] = make_float4((float)(0.5 * (1.0 + c)), (float)(0.5 * (1.0 - c)), (float)s, 0.0f);
}

// What `dt` seconds do to a cell: (T1 decay, T2 decay with the phase of `cycles`, T1 recovery).
extern "C" __global__ void sq_relax(float4* relax, const float* t1, const float* t2,
                                    const double* cycles, const int* at, u32 occupied, double dt) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= occupied) return;
    u32 cell = (u32)at[i];
    float e1 = (float)exp(-dt / ((double)t1[cell] * 1e-3));
    float e2 = (float)exp(-dt / ((double)t2[cell] * 1e-3));
    double s, c, turn = cycles[cell];
    sincos(-TWO_PI_D * (turn - rint(turn)), &s, &c);
    relax[i] = make_float4(e1, (float)c * e2, (float)s * e2, 1.0f - e1);
}

// The rotation of (F_K, F_-K, Z_K) by a pulse of phase `phase`.
struct Pulse {
    float2 ee, ie, iec;
};

__device__ __forceinline__ Pulse sq_pulse(double phase) {
    double ps, pc;
    sincos(phase, &ps, &pc);
    Pulse p = {make_float2((float)(pc * pc - ps * ps), (float)(2.0 * pc * ps)),
               make_float2((float)-ps, (float)pc), make_float2((float)-ps, (float)-pc)};
    return p;
}

__device__ __forceinline__ float2 sq_conj(float2 v) { return make_float2(v.x, -v.y); }

__device__ __forceinline__ float2 sq_row(float2 f, float2 g, float2 fz, const Pulse& p,
                                         float4 q) {
    float2 u = cmul(p.ee, sq_conj(g)), v = cmul(p.ie, fz);
    return make_float2(f.x * q.x + u.x * q.y - v.x * q.z, f.y * q.x + u.y * q.y - v.y * q.z);
}

__device__ __forceinline__ void sq_turned(float2 fa, float2 fb, float2 fz, const Pulse& p,
                                          float4 q, float2* out) {
    out[0] = sq_row(fa, fb, fz, p, q);
    out[1] = sq_row(fb, fa, sq_conj(fz), p, q);
    float2 x = cmul(p.iec, fa), y = cmul(p.ie, sq_conj(fb));
    out[2] = make_float2(fz.x * (q.x - q.y) + (x.x + y.x) * 0.5f * q.z,
                         fz.y * (q.x - q.y) + (x.y + y.y) * 0.5f * q.z);
}

// The rotation a pulse makes beyond free precession, in place of `sq_coef`: the spinor
// `(a, b e^(i phase))` of every cell. `spins` complex64 `(2, cell)` is that of the pulse.
extern "C" __global__ void sq_spin(float4* coef, const float2* spins, const int* at, u32 occupied,
                                   u32 ncell, double phase) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= occupied) return;
    double s, c;
    sincos(phase, &s, &c);
    float2 a = spins[at[i]], b = cmul(spins[(size_t)ncell + at[i]], make_float2((float)c, (float)s));
    coef[i] = make_float4(a.x, a.y, b.x, b.y);
}

// `sq_turned` by the spinor `q` of `sq_spin`: kernels/sequence/spins.rs.
__device__ __forceinline__ void sq_spun(float2 fa, float2 fb, float2 fz, float4 q, float2* out) {
    float2 a = make_float2(q.x, q.y), b = make_float2(q.z, q.w), ac = sq_conj(a);
    float2 aa = cmul(ac, ac), bb = cmul(b, b), ab = cmul(ac, b), c = cmul(a, b);
    float d = q.x * q.x + q.y * q.y - q.z * q.z - q.w * q.w;
    float2 u = cmul(aa, fa), v = cmul(bb, sq_conj(fb)), w = cmul(ab, fz);
    out[0] = make_float2(u.x - v.x + 2.0f * w.x, u.y - v.y + 2.0f * w.y);
    u = cmul(aa, fb), v = cmul(bb, sq_conj(fa)), w = cmul(ab, sq_conj(fz));
    out[1] = make_float2(u.x - v.x + 2.0f * w.x, u.y - v.y + 2.0f * w.y);
    u = cmul(sq_conj(c), fa), v = cmul(c, sq_conj(fb));
    out[2] = make_float2(fz.x * d - u.x - v.x, fz.y * d - u.y - v.y);
}

template <bool SPUN>
__device__ __forceinline__ void sq_flipped(float2 fa, float2 fb, float2 fz, const Pulse& p,
                                           float4 q, float2* out) {
    if (SPUN)
        sq_spun(fa, fb, fz, q, out);
    else
        sq_turned(fa, fb, fz, p, q, out);
}

// What a readout sees of one state just after the period's pulse: slot `from` (0 or 1), rotated,
// times `share`. `of` names the column of `amp` and `coef` that occupied cell i evolves as; without it
// that is column i. `seen` holds a value per cell of the maps, or without `at` one per occupied cell.
// With `add` the value is summed to what the layers before have left there.
template <bool SPUN>
__device__ __forceinline__ void sq_see_of(const float2* amp, float2* seen, const float4* coef,
                                  const int* at, const int* of, u32 occupied, u32 evolved,
                                  u32 state, u32 from, double phase, float share, u32 add) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= occupied) return;
    u32 k = of ? (u32)of[i] : i;
    const float2* a = amp + 3 * (size_t)state * evolved + k;
    float2 v[3];
    sq_flipped<SPUN>(a[0], a[evolved], a[2 * (size_t)evolved], sq_pulse(phase), coef[k], v);
    float2* to = seen + (at ? (u32)at[i] : i);
    float2 sum = add ? *to : make_float2(0.0f, 0.0f);
    *to = make_float2(sum.x + share * v[from].x, sum.y + share * v[from].y);
}

extern "C" __global__ void sq_see(const float2* amp, float2* seen, const float4* coef,
                                  const int* at, const int* of, u32 occupied, u32 evolved,
                                  u32 state, u32 from, double phase, float share, u32 add) {
    sq_see_of<false>(amp, seen, coef, at, of, occupied, evolved, state, from, phase, share, add);
}

extern "C" __global__ void sq_see_spun(const float2* amp, float2* seen, const float4* coef,
                                  const int* at, const int* of, u32 occupied, u32 evolved,
                                  u32 state, u32 from, double phase, float share, u32 add) {
    sq_see_of<true>(amp, seen, coef, at, of, occupied, evolved, state, from, phase, share, add);
}

// `flags` of a route: its slot is `flags & 3`; ADD to the route before it, STORE the sum.
#define ROUTE_ADD 4
#define ROUTE_STORE 8

// One period after its readouts: every state rotated by the pulse, then routed. A route is
// [src, flags, dst, to] with a weighting b; src -1 writes 0. The rows from chunks[c] to chunks[c + 1]
// write slots that no other chunk does, so a thread is (chunk, cell): one per cell alone leaves the
// device waiting for one memory access after the other.
template <bool SPUN>
__device__ __forceinline__ void sq_step_of(const float2* amp, float2* next, const float4* coef,
                                   const float4* relax, const float* adc, const int* at,
                                   const int* routes, const float* b, const int* chunks,
                                   u32 occupied, u32 ncell, u32 total, double phase,
                                   const float* bt, const float* warp) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    u32 i = idx % occupied, cell = (u32)at[i];
    chunks += idx / occupied;
    float4 q = coef[i], left = relax[i];
    float2 xy = make_float2(left.y, left.z);
    double loss = (double)adc[cell];
    Pulse p = sq_pulse(phase);
    int loaded = -1;
    float2 turned[3], sum = make_float2(0.0f, 0.0f);
    for (int n = chunks[0]; n < chunks[1]; ++n) {
        const int* r = routes + 4 * (size_t)n;
        float2 v = make_float2(0.0f, 0.0f);
        if (r[0] >= 0) {
            if (r[0] != loaded) {
                loaded = r[0];
                const float2* a = amp + 3 * (size_t)loaded * occupied + i;
                sq_flipped<SPUN>(a[0], a[occupied], a[2 * (size_t)occupied], p, q, turned);
            }
            u32 from = r[1] & 3;
            v = turned[from];
            v = from == 2 ? make_float2(v.x * left.x, v.y * left.x) : cmul(v, xy);
            if (b[n] > 1e-3f) {
                double tensor[6] = {0.0};
                if (warp)
                    for (u32 a = 0; a < 6; ++a) tensor[a] = bt[6 * (size_t)n + a];
                float w = (float)exp(-weighting(warp, cell, ncell, b[n], tensor) * loss);
                v.x *= w;
                v.y *= w;
            }
        }
        if (r[1] & ROUTE_ADD) v = make_float2(v.x + sum.x, v.y + sum.y);
        sum = v;
        if (!(r[1] & ROUTE_STORE)) continue;
        u32 slot = 3 * r[2] + r[3];
        if (slot == 2) v.x += left.w;  // the recovery of Z at the centre
        next[(size_t)slot * occupied + i] = v;
        if (slot == 0) next[(size_t)occupied + i] = v;  // F_-K of K = 0 is F_K
    }
}

extern "C" __global__ void sq_step(const float2* amp, float2* next, const float4* coef,
                                   const float4* relax, const float* adc, const int* at,
                                   const int* routes, const float* b, const int* chunks,
                                   u32 occupied, u32 ncell, u32 total, double phase,
                                   const float* bt, const float* warp) {
    sq_step_of<false>(amp, next, coef, relax, adc, at, routes, b, chunks, occupied, ncell, total, phase, bt, warp);
}

extern "C" __global__ void sq_step_spun(const float2* amp, float2* next, const float4* coef,
                                   const float4* relax, const float* adc, const int* at,
                                   const int* routes, const float* b, const int* chunks,
                                   u32 occupied, u32 ncell, u32 total, double phase,
                                   const float* bt, const float* warp) {
    sq_step_of<true>(amp, next, coef, relax, adc, at, routes, b, chunks, occupied, ncell, total, phase, bt, warp);
}
