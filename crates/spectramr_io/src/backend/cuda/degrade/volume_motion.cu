// The motion axes on (B, C, D, H, W) complex batches (volume/motion.rs; the host plan and its
// twin are degrade/volume/motion). Every operation the host rounds is an explicit-rounding
// intrinsic in its order, so a pose is the host's bit for bit; the FFT and the phase's sine and
// cosine are not.

#define MM __fmul_rn
#define MA __fadd_rn
#define MS __fsub_rn
#define MD __fdiv_rn

// The centred FFT's shifts folded into indexing, as degrade/kernels.cu.
__device__ __forceinline__ u32 sh(u32 j, u32 n) { u32 v = j + (n + 1) / 2; return v >= n ? v - n : v; }
__device__ __forceinline__ u32 ush(u32 i, u32 n) { u32 v = i + n / 2; return v >= n ? v - n : v; }

// render.rs::moved: the grid of an axis of n voxels at the displacement d.
__device__ __forceinline__ float vm_moved(float lin, float d, u32 n) {
    float steps = (float)(n > 1 ? n - 1 : 1);
    return MA(lin, MM(MD(MM(2.0f, d), steps), n > 1 ? 1.0f : 0.0f));
}

__device__ __forceinline__ float vm_row(const float* q, float x, float y, float z) {
    return MA(MA(MM(x, q[0]), MM(y, q[1])), MM(z, q[2]));
}

// A pose of every volume of x into tmp, ifftshifted over (H, W) and over D when shift_d. form is
// render.rs::Form (5: the image itself); ax and q are the pose's entries of sample 0, ax_s and q_s
// their strides per sample; ax holds D, H and W values, as lin.
extern "C" __global__ void vm_render(const float2* x, float2* tmp, const float* lin,
                                     const float* ax, const float* q, u32 form, u32 ax_s, u32 q_s,
                                     float norm, u32 shift_d, u32 c, u32 d, u32 h, u32 w,
                                     u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w, vol = hw * d, n = i / vol, r = i % vol;
    u32 b = (u32)(n / c), k = (u32)(r / hw), j = (u32)((r / w) % h), e = (u32)(r % w);
    u64 to = (n * d + (shift_d ? sh(k, d) : k)) * hw + (u64)sh(j, h) * w + sh(e, w);
    if (form == 5) {
        tmp[to] = x[i];
        return;
    }
    ax += (u64)b * ax_s;
    q += (u64)b * q_s;
    float z = ax[k], y = ax[d + j], p = ax[d + h + e];
    float gx = p, gy = y, gz = z;
    if (form == 1) {
        gx = vm_row(q, p, y, z);
        gy = vm_row(q + 3, p, y, z);
        gz = vm_row(q + 6, p, y, z);
    } else if (form != 0) {
        float dz, dy, dx;
        if (form == 2) {
            float cs = q[0], sn = q[1];
            dz = q[2];
            dy = MD(MS(MA(MM(sn, p), MM(cs, y)), y), q[3]);
            dx = MD(MS(MS(MM(cs, p), MM(sn, y)), p), q[4]);
        } else if (form == 3) {
            float r2 = MA(MA(MM(z, z), MM(y, y)), MM(p, p));
            float env = MM(q[1], MD(exp_f32(MD(-r2, 0.5f)), norm));
            dz = MM(q[0], MD(MM(env, z), q[2]));
            dy = MM(q[0], MD(MM(env, y), q[3]));
            dx = MM(q[0], MD(MM(env, p), q[4]));
        } else {
            float in = MS(1.0f, MA(MA(z, y), p));
            float bump = in < 0.0f ? 0.0f : in;
            float m = MM(q[0], MM(bump, bump));
            dz = MD(MM(m, q[1]), q[4]);
            dy = MD(MM(m, q[2]), q[5]);
            dx = MD(MM(m, q[3]), q[6]);
        }
        gx = vm_moved(lin[d + h + e], dx, w);
        gy = vm_moved(lin[d + j], dy, h);
        gz = vm_moved(lin[k], dz, d);
    }
    float acc[2];
    gs_tri<2>((const float*)(x + n * vol), 2, 2ull * w, 2ull * hw, w, h, d, gx, gy, gz, form != 1,
              form >= 3, acc);
    tmp[to] = make_float2(acc[0], acc[1]);
}

// The lines of `pose` (every line without `lines`) from the uncentred k-space tmp into acc, each
// times exp(-2 pi i sum_a f_a d_a) over the axes of the bit set `moving` (kz 1, ky 2, kx 4). f
// holds the D, H and W centred frequencies, s one [samples, D, H] table per moving axis in order;
// `first` rounds (-2 pi f) d.
extern "C" __global__ void vm_pick(const float2* tmp, float2* acc, const u32* lines, u32 pose,
                                   const float* f, const float* s, u32 moving, u32 samples,
                                   u32 first, u32 shift_d, u32 c, u32 d, u32 h, u32 w, u64 total) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    u64 hw = (u64)h * w;
    u32 md = (u32)((i / hw) % d), k = shift_d ? ush(md, d) : md, j = ush((u32)((i / w) % h), h);
    u64 line = (u64)k * h + j;
    if (lines && lines[line] != pose) return;
    float2 v = tmp[i];
    if (moving) {
        const float cst = -6.28318530717958648f;
        u64 table = (u64)samples * d * h;
        line += samples > 1 ? i / (hw * d * c) * d * h : 0;
        float at[3] = {f[k], f[d + j], f[d + h + ush((u32)(i % w), w)]}, arg = 0.0f;
        for (u32 a = 0; a < 3; ++a) {
            if (!(moving >> a & 1)) continue;
            arg = first ? MM(MM(cst, at[a]), s[line]) : MA(arg, MM(at[a], s[line]));
            s += table;
        }
        float sn, cs;
        rt_sincos(first ? arg : MM(cst, arg), &sn, &cs);
        v = cmul(v, make_float2(cs, sn));
    }
    acc[i] = v;
}
