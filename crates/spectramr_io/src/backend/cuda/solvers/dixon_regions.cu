// The results of `solvers/qmri/cpu_dixon_regions.rs`: the maximum spanning forest, here in
// Boruvka's rounds, and the votes of its trees in fixed point. A forest holds the parent of a
// voxel and whether the voxel takes the other candidate than its parent.

#define DX_NOISE 2.0
#define DX_JOIN 0.5
#define DX_LEAD 0.05
#define DX_MIX 0x9E3779B1u
#define DX_UNMIX 0x0E8B2F51u
#define DX_ONE 4294967296.0

__device__ __forceinline__ double dx_along(float2 a, float2 b) {
    return (double)a.x * b.x + (double)a.y * b.y;
}
__device__ __forceinline__ double dx_size(float2 a) { return sqrt(dx_along(a, a)); }
__device__ __forceinline__ double dx_relation(const float2* both, ULL hw, ULL v, ULL u) {
    float2 a0 = both[v], a1 = both[hw + v], b0 = both[u], b1 = both[hw + u];
    double equal = fmax(dx_along(a0, b0), dx_along(a1, b1));
    double other = fmax(dx_along(a0, b1), dx_along(a1, b0));
    return (equal - other) / ((dx_size(a0) + DX_NOISE) * (dx_size(b0) + DX_NOISE));
}
__device__ __forceinline__ ULL dx_step(unsigned d, unsigned w) {
    return d < 2 ? d + 1 : (ULL)(d - 1) * w;
}

extern "C" __global__ void dx_forest_start(uint2* forest, unsigned long long hw, unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) forest[(ULL)it * hw + v] = make_uint2((unsigned)v, 0u);
}

// The strongest pair that leaves each tree, at its root.
extern "C" __global__ void dx_forest_best(const float2* both, const uint2* forest, ULL* best,
                                          unsigned h, unsigned w, unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    unsigned y = (unsigned)(v / w), x = (unsigned)(v % w);
    SV_ITEMS(it, items) {
        const uint2* f = forest + (ULL)it * hw;
        for (unsigned d = 0; d < 4; d++) {
            if (d < 2 ? x + d + 1 >= w : y + d - 1 >= h) continue;
            ULL u = v + dx_step(d, w);
            unsigned a = f[v].x, b = f[u].x;
            if (a == b) continue;
            double k = fabs(dx_relation(both + (ULL)it * 2 * hw, hw, v, u));
            if (!(k > DX_JOIN)) continue;
            ULL key = ((ULL)(k * 1073741824.0) << 32) | ((unsigned)(4 * v + d) * DX_MIX);
            atomicMax(best + (ULL)it * hw + a, key);
            atomicMax(best + (ULL)it * hw + b, key);
        }
    }
}

// Each root joins the tree across its pair; of two that chose the same pair the smaller stays.
extern "C" __global__ void dx_forest_hook(const float2* both, const uint2* forest, const ULL* best,
                                          uint2* next, unsigned h, unsigned w, unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        const uint2* f = forest + (ULL)it * hw;
        const ULL* b = best + (ULL)it * hw;
        uint2 to = f[v];
        if (to.x == v && b[v]) {
            unsigned edge = (unsigned)b[v] * DX_UNMIX;
            ULL p = edge / 4, q = p + dx_step(edge % 4, w);
            unsigned other = f[p].x == v ? f[q].x : f[p].x;
            if (b[other] != b[v] || other < v) {
                unsigned differ = dx_relation(both + (ULL)it * 2 * hw, hw, p, q) < 0.0;
                to = make_uint2(other, f[p].y ^ f[q].y ^ differ);
            }
        }
        next[(ULL)it * hw + v] = to;
    }
}

// Every voxel straight under its root.
extern "C" __global__ void dx_forest_flat(const uint2* next, uint2* forest, unsigned long long hw,
                                          unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        const uint2* n = next + (ULL)it * hw;
        uint2 at = n[v];
        while (n[at.x].x != at.x) at = make_uint2(n[at.x].x, at.y ^ n[at.x].y);
        forest[(ULL)it * hw + v] = at;
    }
}

// The votes of a tree for the first candidate of its root, and the most there could be. Without
// rows the field is compared with 0.
extern "C" __global__ void dx_votes(const float2* both, const uint2* forest, const float2* rows,
                                    const float2* totals, long long* votes, long long* most,
                                    unsigned h, unsigned w, unsigned r, unsigned items) {
    ULL v = SV_E, hw = (ULL)h * w;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * hw;
        double2 g = make_double2(1.0, 0.0);
        double total = 1.0;
        if (rows) {
            g = dx_column(rows + at, v, h, w, r);
            total = dx_column(totals + at, v, h, w, r).x;
        }
        float2 a = both[2 * at + v], b = both[2 * at + hw + v];
        double k = 1.0 / (dx_size(a) + DX_NOISE);
        double2 d = make_double2(((double)a.x - b.x) * k, ((double)a.y - b.y) * k);
        double toward = total > 0.0 ? (d.x * g.x + d.y * g.y) / total : 0.0;
        long long n = llrint(toward * DX_ONE);
        uint2 f = forest[at + v];
        atomicAdd((ULL*)votes + at + f.x, (ULL)(f.y ? -n : n));
        atomicAdd((ULL*)most + at + f.x, (ULL)llrint(sqrt(cx_size2(d)) * DX_ONE));
    }
}

// Each voxel's phasor under the decision of its tree, 0 where the votes do not make one.
extern "C" __global__ void dx_decide(const float2* both, const uint2* forest,
                                     const long long* votes, const long long* most,
                                     float2* chosen, unsigned long long hw, unsigned items) {
    ULL v = SV_E;
    if (v >= hw) return;
    SV_ITEMS(it, items) {
        ULL at = (ULL)it * hw;
        uint2 f = forest[at + v];
        long long n = votes[at + f.x];
        bool none = (double)llabs(n) <= DX_LEAD * (double)most[at + f.x];
        bool first = (n > 0) != (f.y != 0);
        chosen[at + v] = none ? make_float2(0.f, 0.f) : both[2 * at + (first ? 0 : hw) + v];
    }
}
