// kernels/parcels.rs on CUDA: a block per kind, its threads share the parcels and step together, so
// that each asked pulse is one sum over the block, in a fixed order.

#define PA_THREADS 256
// Parcels of one thread; PARCELS of parcels.rs over PA_THREADS.
#define PA_OWN 64

struct PaScan {
    const double* kind;    // e1, fall (2), then per bin cos, sin and the rest's signal (2)
    const float* table;    // (level, edge)
    const float* train;    // (pulse, 3 + group): level, lift, volume the group holds, turns
    const float* groups;   // (group, 3): parcels, first volume, volume of one
    unsigned int levels, edges, ngroup, bins;
    float low, width;
};

// Which group a parcel is of, and its first edge.
struct PaParcel {
    unsigned int group, edge;
    float middle;
};

__device__ PaParcel pa_parcel(const PaScan& s, unsigned int i) {
    PaParcel p = {0, i, 0.0f};
    unsigned int first = 0;
    while (i - first >= (unsigned int)s.groups[3 * p.group]) {
        first += (unsigned int)s.groups[3 * p.group];
        ++p.group;
    }
    p.edge = i + p.group;
    const float* g = s.groups + 3 * p.group;
    p.middle = g[1] + ((float)(i - first) + 0.5f) * g[2];
    return p;
}

// The bin of parcel `p` at a pulse, -1 outside; whether the ventricle has no room for it.
__device__ int pa_place(const PaScan& s, const PaParcel& p, unsigned int pulse, bool& gone,
                        float& length, float& height) {
    const float* now = s.train + (size_t)pulse * (3 + s.ngroup);
    unsigned int row = (unsigned int)now[0];
    if (row > s.levels - 2) row = s.levels - 2;
    float on = now[0] - (float)row;
    const float* t = s.table + (size_t)row * s.edges + p.edge;
    float a = t[0] + (t[s.edges] - t[0]) * on + now[1];
    float b = t[1] + (t[s.edges + 1] - t[1]) * on + now[1];
    gone = p.middle > now[2 + p.group];
    height = 0.5f * (a + b);
    float at = (height - s.low) / s.width;
    length = 0.0f;
    if (gone || !(at >= 0.0f && at < (float)s.bins)) return -1;
    float high = s.low + s.width * (float)s.bins;
    length = fminf(b, high) - fmaxf(a, s.low);
    return (int)at;
}

template <typename R>
struct PaState {
    R x, y, z;
};

// One repetition of an equilibrium `whole`, then the pulse.
template <typename R>
__device__ void pa_step(PaState<R>& m, const double* kind, int bin, bool gone, R whole) {
    if (gone) {
        m.x = m.y = (R)0;
        m.z = whole;
        return;
    }
    R e1 = (R)kind[0], re = (R)kind[1], im = (R)kind[2];
    R x = m.x * re - m.y * im, y = m.x * im + m.y * re;
    R z = m.z * e1 + whole * (R)(1.0 - kind[0]);
    if (bin >= 0) {
        R c = (R)kind[3 + 4 * bin], s = (R)kind[4 + 4 * bin], turned = c * x + s * z;
        z = c * z - s * x;
        x = turned;
    }
    m.x = x;
    m.y = y;
    m.z = z;
}

// The transverse part of `m` turned by `-turns`, as a pulse whose phase has grown by them sees it.
__device__ void pa_turn(PaState<float>& m, float turns) {
    float s, c;
    sincospif(-2.0f * (turns - rintf(turns)), &s, &c);
    float x = m.x * c - m.y * s;
    m.y = m.x * s + m.y * c;
    m.x = x;
}

// What a lap that made `lap` of the unit vectors and `own` of nothing repeats for ever.
__device__ PaState<double> pa_fixed(const PaState<double> lap[3], const PaState<double>& own) {
    double a[3][4];
    for (int j = 0; j < 3; ++j) {
        a[0][j] = (j == 0) - lap[j].x;
        a[1][j] = (j == 1) - lap[j].y;
        a[2][j] = (j == 2) - lap[j].z;
    }
    a[0][3] = own.x;
    a[1][3] = own.y;
    a[2][3] = own.z;
    // I - lap is far from singular on its diagonal: a lap shrinks every vector.
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            if (r == c) continue;
            double f = a[r][c] / a[c][c];
            for (int j = c; j < 4; ++j) a[r][j] -= f * a[c][j];
        }
    }
    return {a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]};
}

extern "C" __global__ void pa_follow(const double* kinds, const float* table, const float* train,
                                     const float* groups, const int* due, float* out,
                                     unsigned int pulses, unsigned int parcels, unsigned int levels,
                                     unsigned int edges, unsigned int ngroup, unsigned int bins,
                                     unsigned int nkind, unsigned int wanted, unsigned int periodic,
                                     float low, float width, float spoil_before, float spoil_now,
                                     unsigned int turning) {
    unsigned int k = blockIdx.x, t = threadIdx.x;
    if (k >= nkind) return;
    const double* kind = kinds + (size_t)k * (3 + 4 * bins);
    PaScan s = {kind, table, train, groups, levels, edges, ngroup, bins, low, width};
    PaParcel p[PA_OWN];
    PaState<float> m[PA_OWN];
    float last[PA_OWN];
    unsigned int own = 0;
    for (unsigned int i = t; i < parcels; i += PA_THREADS) {
        PaParcel me = pa_parcel(s, i);
        PaState<float> start = {0.0f, 0.0f, 1.0f};
        if (periodic) {
            PaState<double> lap[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, rest = {0, 0, 0};
            for (unsigned int q = 0; q < pulses; ++q) {
                bool gone;
                float length, height;
                int bin = pa_place(s, me, q, gone, length, height);
                for (int j = 0; j < 3; ++j) pa_step<double>(lap[j], kind, bin, gone, 0.0);
                pa_step<double>(rest, kind, bin, gone, 1.0);
            }
            PaState<double> f = pa_fixed(lap, rest);
            start = {(float)f.x, (float)f.y, (float)f.z};
        }
        p[own] = me;
        m[own++] = start;
    }
    __shared__ float sum[4][PA_THREADS];
    for (unsigned int q = 0; q < pulses; ++q) {
        float mine[4][4] = {};
        int at = due[q];
        float grown = train[(size_t)q * (3 + ngroup) + 2 + ngroup];
        for (unsigned int i = 0; i < own; ++i) {
            bool gone;
            float length, height;
            int bin = pa_place(s, p[i], q, gone, length, height);
            if (turning) {
                if (q > 0) pa_turn(m[i], grown + spoil_before * last[i] + spoil_now * height);
                last[i] = height;
            }
            pa_step<float>(m[i], kind, bin, gone, 1.0f);
            if (at < 0 || bin < 0) continue;
            float* to = mine[p[i].group];
            to[0] += length * m[i].x;
            to[1] += length * m[i].y;
            to[2] += length * (float)kind[5 + 4 * bin];
            to[3] += length * (float)kind[6 + 4 * bin];
        }
        if (at < 0) continue;
        for (unsigned int g = 0; g < ngroup; ++g) {
            for (int c = 0; c < 4; ++c) sum[c][t] = mine[g][c];
            for (unsigned int half = PA_THREADS / 2; half > 0; half /= 2) {
                __syncthreads();
                if (t < half)
                    for (int c = 0; c < 4; ++c) sum[c][t] += sum[c][t + half];
            }
            __syncthreads();
            if (t < 4) out[4 * (((size_t)k * wanted + at) * ngroup + g) + t] = sum[t][0];
            __syncthreads();
        }
    }
}
