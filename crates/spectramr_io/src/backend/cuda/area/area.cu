// F.interpolate(mode="area") on torch's stream (kernels/interp/area.rs is the host twin): one
// thread per output element sums its window from zero in (z, y, x) order and divides by kz, ky,
// kx in turn. Every float operation is an explicit-rounding intrinsic, so NVRTC's default
// --fmad=true cannot contract anything and each output is the host's bit for bit.

typedef unsigned int U;
typedef unsigned long long ULL;

#define AREA(name, T, ADD, DIV)                                                              \
    extern "C" __global__ void name(const T* __restrict__ x, T* __restrict__ out, U z, U y, \
                                    U w, U zo, U yo, U wo, ULL total) {                      \
        for (ULL o = blockIdx.x * (ULL)blockDim.x + threadIdx.x; o < total;                  \
             o += (ULL)gridDim.x * blockDim.x) {                                             \
            ULL t = o;                                                                       \
            U ox = t % wo; t /= wo;                                                          \
            U oy = t % yo; t /= yo;                                                          \
            U oz = t % zo; ULL p = t / zo;                                                   \
            U z0 = (ULL)oz * z / zo, z1 = ((ULL)(oz + 1) * z + zo - 1) / zo;                 \
            U y0 = (ULL)oy * y / yo, y1 = ((ULL)(oy + 1) * y + yo - 1) / yo;                 \
            U x0 = (ULL)ox * w / wo, x1 = ((ULL)(ox + 1) * w + wo - 1) / wo;                 \
            const T* v = x + p * z * y * w;                                                  \
            T s = (T)0;                                                                      \
            for (U iz = z0; iz < z1; ++iz)                                                   \
                for (U iy = y0; iy < y1; ++iy) {                                             \
                    const T* row = v + ((ULL)iz * y + iy) * w;                               \
                    for (U ix = x0; ix < x1; ++ix) s = ADD(s, row[ix]);                      \
                }                                                                            \
            s = DIV(s, (T)(z1 - z0));                                                        \
            s = DIV(s, (T)(y1 - y0));                                                        \
            out[o] = rt_canon(DIV(s, (T)(x1 - x0)));                                         \
        }                                                                                    \
    }
AREA(area_f32, float, __fadd_rn, __fdiv_rn)
AREA(area_f64, double, __dadd_rn, __ddiv_rn)
