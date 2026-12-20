// The mask of `family.cu`'s kinds: one block per plane turns the plan, the sorted keys and the
// permutations into the plane (the families' geometry, bitwise `masks/{points,lines}.rs`).
// ---- ensure_budget on unit flags `uf` (lines when per > 1): returns whether DC is to be set ----
__device__ bool ensure_budget(u32* uf, u32* fl, u32* sc, const u32* prio, i64 desired, u32 n, i64 per,
                              i64 total) {
    if (desired <= 0) return false;
    desired = imin(desired, total);
    u32 part = 0;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) part += uf[i] ? 1u : 0u;
    i64 current = (i64)block_sum(part) * per, diff = desired - current;
    if (diff == 0) return false;
    u32 want = diff > 0 ? 0u : 1u;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) fl[i] = (uf[prio[i]] != 0) == (want != 0);
    __syncthreads();
    i64 held = block_exscan(fl, sc, n);
    if (diff > 0) {
        if (held == 0) return false;
        i64 k = imin((diff + per - 1) / per, held);
        for (u32 i = threadIdx.x; i < n; i += blockDim.x)
            if (fl[i] && (i64)sc[i] < k) uf[prio[i]] = 1;
    } else {
        i64 k = (-diff + per - 1) / per;
        if (held <= k) return false;
        for (u32 i = threadIdx.x; i < n; i += blockDim.x)
            if (fl[i] && (i64)sc[i] >= held - k) uf[prio[i]] = 0;
    }
    __syncthreads();
    return true;
}

// learned_pattern.rs: the stored plane, nearest-resized by torch's legacy rule.
__device__ __forceinline__ u32 nearest(u32 o, u32 in, u32 d) {
    float s = __fdiv_rn((float)in, (float)o);
    u32 v = (u32)floorf(__fmul_rn((float)d, s));
    return v < in - 1 ? v : in - 1;
}

// ---- the mask: block b builds plane b ----
extern "C" __global__ void fm_mask(const i64* plan, int* status, const u64* keys, const u32* vals,
                                   const u32* perm1, const u32* perm2, u32* uf, u32* fl, u32* sc, u32* pk,
                                   u8* out, u32 kind, u32 rows_mode, u32 h, u32 w, u32 pad, double s0,
                                   double s1, double s2, const u8* pat, u32 ph, u32 pw,
                                   const double* table) {
    u32 b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    // multi_mask (`rows_mode == 2`) planned its axis per item.
    bool rows = rows_mode == 2 ? plan[(u64)b * PW + P_ROWS] != 0 : rows_mode != 0;
    i64 H = h, W = w, total = H * W, n = rows ? H : W;
    u8* ob = out + (u64)b * total;
    if (status[b]) {
        for (i64 i = tid; i < total; i += nt) ob[i] = 0;
        return;
    }
    const i64* P = plan + (u64)b * PW;
    if (kind == FK_MULTI) kind = FK_UNIFORM;
    if (kind == FK_TRAJ) {  // first hit before the prefix length, the core marked -1
        double samples = __longlong_as_double(P[P_F]);
        for (i64 i = tid; i < total; i += nt) ob[i] = table[i] < samples ? 1 : 0;
        return;
    }
    bool lines = kind == FK_UNIFORM || kind == FK_VD1D || kind == FK_DNESTED_LINES;
    u32 units = lines ? (u32)n : (u32)total;
    u64 cap = (u64)total;
    u32 *ufb = uf + b * cap, *flb = fl + b * cap, *scb = sc + b * cap, *pkb = pk + b * cap;
    const u32 *p1 = perm1 + b * cap, *p2 = perm2 + b * cap;
    const u64* kb = keys + (u64)b * pad;
    const u32* vb = vals + (u64)b * pad;
    bool dc = false;

    if (kind == FK_PF || kind == FK_LOWPASS || kind == FK_LEARNED) {
        i64 k = imax(py_round(__dmul_rn((double)n, s2)), n - n / 2);
        Patch p = patch_of(H, W, kind == FK_LOWPASS ? __longlong_as_double(P[P_F]) : s1);
        for (i64 i = tid; i < total; i += nt) {
            i64 r = i / W, c = i % W;
            bool v;
            if (kind == FK_LEARNED) v = pat[(u64)nearest(h, ph, (u32)r) * pw + nearest(w, pw, (u32)c)] != 0;
            else if (kind == FK_LOWPASS) v = in_patch(p, r, c);
            else v = (rows ? r : c) >= n - k || in_patch(p, r, c);
            ob[i] = v ? 1 : 0;
        }
        return;
    }

    for (u32 i = tid; i < units; i += nt) ufb[i] = 0;
    __syncthreads();

    if (kind == FK_LINEAR || kind == FK_NESTED) {
        Patch p = patch_of(H, W, s0);
        for (i64 i = tid; i < total; i += nt) ufb[i] = in_patch(p, i / W, i % W) ? 1 : 0;
        __syncthreads();
        i64 need = P[P_K];
        if (kind == FK_LINEAR) {
            for (i64 i = tid; i < total; i += nt) { flb[i] = !ufb[i]; pkb[i] = 0; }
            __syncthreads();
            block_exscan(flb, scb, (u32)total);
            for (i64 i = tid; i < P[P_N1] && i < need; i += nt) pkb[p1[i]] = 1;
            __syncthreads();
            for (i64 i = tid; i < total; i += nt)
                if (flb[i] && pkb[scb[i]]) ufb[i] = 1;
        } else if (need > 0) {
            for (i64 i = tid; i < total; i += nt) flb[i] = ufb[p1[i]] == 0;
            __syncthreads();
            block_exscan(flb, scb, (u32)total);
            for (i64 i = tid; i < total; i += nt)
                if (flb[i] && (i64)scb[i] < need) ufb[p1[i]] = 1;
        }
        __syncthreads();
    } else if (kind == FK_UNIFORM) {
        for (i64 l = tid; l < n; l += nt) { ufb[l] = (l >= P[P_BLO] && l < P[P_BLO] + P[P_BLEN]); flb[l] = 0; pkb[l] = 0; }
        __syncthreads();
        for (i64 l = tid; l < n; l += nt) flb[l] = !ufb[l];
        __syncthreads();
        block_exscan(flb, scb, (u32)n);
        i64 rem = P[P_K];
        if (rem > 0 && P[P_N1] > 0) {
            for (i64 i = tid; i < P[P_N1] && i < rem; i += nt) pkb[p1[i]] = 1;
            __syncthreads();
            for (i64 l = tid; l < n; l += nt)
                if (flb[l] && pkb[scb[l]]) ufb[l] = 1;
        }
        __syncthreads();
        dc = ensure_budget(ufb, flb, scb, p2, P[P_D], (u32)n, rows ? W : H, total);
    } else {  // the families that take the first K units of a sort
        i64 take = P[P_K];
        if (kind == FK_CAVA || kind == FK_POISSON) {
            Patch p = patch_of(H, W, s1);
            for (i64 i = tid; i < total; i += nt) ufb[i] = in_patch(p, i / W, i % W) ? 1 : 0;
            __syncthreads();
        }
        if (kind == FK_VD || kind == FK_DNESTED || kind == FK_DNESTED_LINES) {
            u32 a = 0, c = 0;
            for (u32 i = tid; i < pad; i += nt) {
                a += kb[i] < 0x100000000ull ? 1u : 0u;
                c += (kb[i] >= 0x100000000ull && kb[i] != MAXKEY) ? 1u : 0u;
            }
            i64 ncore = block_sum(a), npos = block_sum(c);
            bool short_ = kind == FK_VD ? (take > ncore && take - ncore > npos) : (npos < (i64)units - ncore);
            if (short_) {
                if (tid == 0) status[b] = S_SHORT;
                for (i64 i = tid; i < total; i += nt) ob[i] = 0;
                return;
            }
        }
        for (i64 i = tid; i < pad && i < take; i += nt)
            if (kb[i] != MAXKEY) ufb[vb[i]] = 1;
        __syncthreads();
        if (kind == FK_VD1D || kind == FK_VD2D || kind == FK_CAVA || kind == FK_POISSON)
            dc = ensure_budget(ufb, flb, scb, p2, P[P_D], units, kind == FK_VD1D ? (rows ? W : H) : 1, total);
    }

    for (i64 i = tid; i < total; i += nt) {
        u32 u = lines ? (u32)(rows ? i / W : i % W) : (u32)i;
        ob[i] = (ufb[u] || (dc && i == (H / 2) * W + W / 2)) ? 1 : 0;
    }
}
