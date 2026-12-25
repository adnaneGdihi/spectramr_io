// Complex products of double2.

__device__ __forceinline__ double2 cx_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 cx_conj(double2 a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ double cx_size2(double2 a) { return a.x * a.x + a.y * a.y; }
