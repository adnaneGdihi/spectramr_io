// The cascade's nesting on the device (timestep.rs::cascade_into, `enforce_nested`): raw counts,
// a running AND over the timesteps and the owner's shortfall test, per rung.

// Block t counts the sampled bins of rung t.
extern "C" __global__ void tn_count(const u8* m, u32 plane, u32* counts) {
    const u8* row = m + (u64)blockIdx.x * plane;
    u32 part = 0;
    for (u32 i = threadIdx.x; i < plane; i += blockDim.x) part += row[i] ? 1u : 0u;
    u32 s = block_sum(part);
    if (threadIdx.x == 0) counts[blockIdx.x] = s;
}

// Rung t keeps the bins every earlier rung kept: one thread per bin, rungs in order.
extern "C" __global__ void tn_and(u8* m, u32 steps, u32 plane) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= plane) return;
    u8 run = 1;
    for (u32 t = 0; t < steps; ++t) {
        run = (run && m[(u64)t * plane + i]) ? 1 : 0;
        m[(u64)t * plane + i] = run;
    }
}

// A rung that keeps less than `tol` of its own draw is an error of its item (code S_NEST); the
// two aux slots hold the kept and the raw fractions.
extern "C" __global__ void tn_check(const u32* raw, const u32* kept, u32 plane, double tol, int* status,
                                    double* aux, u32 steps) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= steps || status[t]) return;
    double kf = __ddiv_rn((double)kept[t], (double)plane), rf = __ddiv_rn((double)raw[t], (double)plane);
    if (kf < __dmul_rn(tol, rf)) {
        status[t] = S_NEST;
        aux[2 * t] = kf;
        aux[2 * t + 1] = rf;
    }
}
