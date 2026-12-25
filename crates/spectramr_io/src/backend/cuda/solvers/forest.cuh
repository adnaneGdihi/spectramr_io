// The maximum spanning forest of `solvers/forest.rs` in Boruvka's rounds. A forest holds the
// parent of a voxel and the voxel's number less its parent's, modulo 2^32. A graph `G` has
// `EDGES` pairs per voxel: `end(v, d, &u)` names the other voxel of pair d, `key(item, v, u, id)`
// is 0 for a pair that joins nothing, `turn(item, v, u)` is the number of u less that of v.

#define FO_MIX 0x9E3779B1u
#define FO_UNMIX 0x0E8B2F51u

__device__ __forceinline__ ULL fo_key(unsigned strength, unsigned id) {
    return ((ULL)strength << 32) | (id * FO_MIX);
}

// The strongest pair that leaves each tree, at its root; `best` starts at 0.
template <typename G>
__device__ __forceinline__ void fo_best(const G& g, const uint2* forest, ULL* best, ULL n,
                                        unsigned items) {
    ULL v = SV_E;
    if (v >= n) return;
    SV_ITEMS(it, items) {
        const uint2* f = forest + (ULL)it * n;
        for (unsigned d = 0; d < G::EDGES; d++) {
            ULL u;
            if (!g.end(v, d, &u)) continue;
            unsigned a = f[v].x, b = f[u].x;
            if (a == b) continue;
            ULL key = g.key(it, v, u, (unsigned)(G::EDGES * v + d));
            if (key == 0) continue;
            atomicMax(best + (ULL)it * n + a, key);
            atomicMax(best + (ULL)it * n + b, key);
        }
    }
}

// Each root joins the tree across its pair; of two that chose the same pair the smaller stays.
template <typename G>
__device__ __forceinline__ void fo_hook(const G& g, const uint2* forest, const ULL* best,
                                        uint2* next, ULL n, unsigned items) {
    ULL v = SV_E;
    if (v >= n) return;
    SV_ITEMS(it, items) {
        const uint2* f = forest + (ULL)it * n;
        const ULL* b = best + (ULL)it * n;
        uint2 to = f[v];
        if (to.x == v && b[v]) {
            unsigned id = (unsigned)b[v] * FO_UNMIX;
            ULL p = id / G::EDGES, q = p;
            g.end(p, id % G::EDGES, &q);
            bool first = f[p].x == v;
            unsigned other = first ? f[q].x : f[p].x;
            if (b[other] != b[v] || other < v) {
                unsigned turn = (unsigned)g.turn(it, p, q);
                unsigned sum = first ? f[q].y - turn - f[p].y : f[p].y + turn - f[q].y;
                to = make_uint2(other, sum);
            }
        }
        next[(ULL)it * n + v] = to;
    }
}

extern "C" __global__ void fo_start(uint2* forest, unsigned long long n, unsigned items) {
    ULL v = SV_E;
    if (v >= n) return;
    SV_ITEMS(it, items) forest[(ULL)it * n + v] = make_uint2((unsigned)v, 0u);
}

// Every voxel straight under its root.
extern "C" __global__ void fo_flat(const uint2* next, uint2* forest, unsigned long long n,
                                   unsigned items) {
    ULL v = SV_E;
    if (v >= n) return;
    SV_ITEMS(it, items) {
        const uint2* up = next + (ULL)it * n;
        uint2 at = up[v];
        while (up[at.x].x != at.x) at = make_uint2(up[at.x].x, at.y + up[at.x].y);
        forest[(ULL)it * n + v] = at;
    }
}
