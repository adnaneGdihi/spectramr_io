// The plane of a shared (litems, lframes) array for image plane q: solvers/types.rs::Lead::at.
__device__ __forceinline__ ULL sv_lead(unsigned q, unsigned frames, unsigned litems,
                                       unsigned lframes) {
    return (ULL)(q / frames % litems) * lframes + q % frames % lframes;
}
