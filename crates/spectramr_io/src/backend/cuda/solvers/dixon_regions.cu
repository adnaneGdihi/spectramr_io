// The results of `solvers/qmri/cpu_dixon_regions.rs`: the forest of `forest.cuh` over the pairs
// that settle a choice, and the votes of its trees in fixed point. The number of a voxel is odd
// where it takes the other candidate than its root.

#define DX_NOISE 2.0
#define DX_JOIN 0.5
#define DX_LEAD 0.05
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

// The pairs with the next and second next voxel of the row and of the column.
struct DxPairs {
    enum { EDGES = 4 };
    const float2* both;
    ULL hw;
    unsigned h, w;
    __device__ __forceinline__ bool end(ULL v, unsigned d, ULL* u) const {
        *u = v + dx_step(d, w);
        return d < 2 ? v % w + d + 1 < w : v / w + d - 1 < h;
    }
    __device__ __forceinline__ double relation(unsigned it, ULL v, ULL u) const {
        return dx_relation(both + (ULL)it * 2 * hw, hw, v, u);
    }
    __device__ __forceinline__ ULL key(unsigned it, ULL v, ULL u, unsigned id) const {
        double k = fabs(relation(it, v, u));
        return k > DX_JOIN ? fo_key((unsigned)(k * 1073741824.0), id) : 0;
    }
    __device__ __forceinline__ int turn(unsigned it, ULL v, ULL u) const {
        return relation(it, v, u) < 0.0;
    }
};

extern "C" __global__ void dx_forest_best(const float2* both, const uint2* forest, ULL* best,
                                          unsigned h, unsigned w, unsigned items) {
    fo_best(DxPairs{both, (ULL)h * w, h, w}, forest, best, (ULL)h * w, items);
}
extern "C" __global__ void dx_forest_hook(const float2* both, const uint2* forest, const ULL* best,
                                          uint2* next, unsigned h, unsigned w, unsigned items) {
    fo_hook(DxPairs{both, (ULL)h * w, h, w}, forest, best, next, (ULL)h * w, items);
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
        atomicAdd((ULL*)votes + at + f.x, (ULL)(f.y & 1 ? -n : n));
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
        bool first = (n > 0) != ((f.y & 1) != 0);
        chosen[at + v] = none ? make_float2(0.f, 0.f) : both[2 * at + (first ? 0 : hw) + v];
    }
}
