// CoilCombineTransform, chain mount (transforms/project/combine.rs). The centred 2-D FFT over
// (H, W) is ifftshift -> cuFFT -> fftshift with 1/sqrt(HW): the gather writes the ifftshift and
// the image-domain kernels read cuFFT's output at its own index (fftshift then ifftshift is the
// identity), so only the maps lookup and the final scatter shift. Data are (B, C, H, W, D)
// complex (kind 0 c8, 1 c16) or interleaved real channel pairs (2 f4, 3 f8), narrowed to float32.
#define CB_GROUP 16

__device__ __forceinline__ float2 cb_ld(const void* x, unsigned kind, u64 item, unsigned c,
                                        unsigned ch, unsigned y, unsigned xx, unsigned d,
                                        unsigned H, unsigned W, unsigned D) {
    u64 hw = (u64)H * W, at = ((u64)y * W + xx) * D + d;
    if (kind >= 2) {
        u64 re = ((item * c + ch) * 2) * hw * D + at, im = re + hw * D;
        if (kind == 2) return make_float2(((const float*)x)[re], ((const float*)x)[im]);
        return make_float2((float)((const double*)x)[re], (float)((const double*)x)[im]);
    }
    u64 e = (item * c + ch) * hw * D + at;
    if (kind == 0) return ((const float2*)x)[e];
    double2 v = ((const double2*)x)[e];
    return make_float2((float)v.x, (float)v.y);
}

// z[(item, ch, d), k, l] = x[(k + H/2) % H, (l + W/2) % W]; one thread per element of z.
extern "C" __global__ void cb_gather(const void* x, unsigned kind, float2* z, unsigned b,
                                     unsigned c, unsigned H, unsigned W, unsigned D) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, hw = (u64)H * W;
    if (t >= (u64)b * c * D * hw) return;
    unsigned l = (unsigned)(t % W), k = (unsigned)((t / W) % H);
    u64 r = t / hw;
    unsigned d = (unsigned)(r % D);
    u64 ic = r / D;
    z[t] = cb_ld(x, kind, ic / c, c, (unsigned)(ic % c), (k + H / 2) % H, (l + W / 2) % W, d, H,
                 W, D);
}

__device__ __forceinline__ float2 cb_img(const float2* a, float s) {
    float2 v = *a;
    return make_float2(v.x * s, v.y * s);
}

// sqrt(sum |v|^2) over coils [c0, c1) of image pixel p (|v| squared, as reduce.rs accumulates),
// partial sums of 16 coils added in order.
__device__ float cb_rss(const float2* a, u64 base, u64 stride, unsigned c0, unsigned c1, float s,
                        int comp) {
    float acc = 0.0f;
    for (unsigned g = c0; g < c1; g += CB_GROUP) {
        float part = 0.0f;
        for (unsigned ch = g; ch < min(g + CB_GROUP, c1); ++ch) {
            float2 v = cb_img(a + base + ch * stride, s);
            float m = comp == 0 ? fabsf(v.x) : comp == 1 ? fabsf(v.y) : hypot_cr(v.x, v.y);
            float q = m * m;
            part = part + q;
        }
        acc = g == c0 ? part : acc + part;
    }
    return sqrtf(acc);
}

// The image-domain combination of k-space position (k, l), written as the forward FFT's input
// f[(item, d'), k, l]. method 0 rss (pair: adjacent slices as re/im), 2 rss_per_channel, 3 sense.
extern "C" __global__ void cb_combine(const float2* a, float2* f, unsigned method, unsigned pair,
                                      const void* maps, unsigned mkind, unsigned b, unsigned c,
                                      unsigned H, unsigned W, unsigned D, unsigned Do, float s) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, hw = (u64)H * W;
    if (t >= (u64)b * Do * hw) return;
    u64 q = t % hw, r = t / hw;
    unsigned dout = (unsigned)(r % Do);
    u64 item = r / Do, stride = (u64)D * hw;
    float2 o;
    if (method == 0) {
        unsigned d = pair ? 2 * dout : dout;
        float re = cb_rss(a, (item * c * D + d) * hw + q, stride, 0, c, s, 2);
        float im = pair ? cb_rss(a, (item * c * D + d + 1) * hw + q, stride, 0, c, s, 2) : 0.0f;
        o = make_float2(re, im);
    } else if (method == 2) {
        u64 base = (item * c * D + dout) * hw + q;
        o = make_float2(cb_rss(a, base, stride, 0, c, s, 0), cb_rss(a, base, stride, 0, c, s, 1));
    } else {
        unsigned k = (unsigned)(q / W), l = (unsigned)(q % W);
        unsigned y = (k + H / 2) % H, xx = (l + W / 2) % W;
        float nr = 0.0f, ni = 0.0f, den = 0.0f;
        for (unsigned g = 0; g < c; g += CB_GROUP) {
            float gr = 0.0f, gi = 0.0f, gd = 0.0f;
            for (unsigned ch = g; ch < min(g + CB_GROUP, c); ++ch) {
                float2 m = cb_ld(maps, mkind, item, c, ch, y, xx, dout, H, W, D);
                float2 x = cb_img(a + ((item * c + ch) * D + dout) * hw + q, s);
                gr = gr + (m.x * x.x + m.y * x.y);
                gi = gi + (m.x * x.y - m.y * x.x);
                float mag = hypot_cr(m.x, m.y);
                gd = gd + mag * mag;
            }
            if (g == 0) { nr = gr; ni = gi; den = gd; }
            else { nr = nr + gr; ni = ni + gi; den = den + gd; }
        }
        float dd = den + 1e-8f;
        o = make_float2(nr / dd, ni / dd);
    }
    f[t] = o;
}

// rss_image: out (B, groups, H, W, D) real, the image at its centred position.
extern "C" __global__ void cb_rss_image(const float2* a, float* out, unsigned b, unsigned c,
                                        unsigned groups, unsigned H, unsigned W, unsigned D,
                                        float s) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, hw = (u64)H * W;
    if (t >= (u64)b * groups * hw * D) return;
    unsigned d = (unsigned)(t % D);
    u64 p = t / D;
    unsigned xx = (unsigned)(p % W), y = (unsigned)((p / W) % H);
    u64 r = p / hw;
    unsigned g = (unsigned)(r % groups);
    u64 item = r / groups;
    unsigned per = c / groups;
    u64 q = (u64)((y + H - H / 2) % H) * W + (xx + W - W / 2) % W;
    out[t] = rt_canon(cb_rss(a, (item * c * D + d) * hw + q, (u64)D * hw, g * per, (g + 1) * per, s, 2));
}

// The forward FFT's output f[(item, d), k, l] at its centred position, as float32 [Re, Im]
// channels: out (B, 2, H, W, D).
extern "C" __global__ void cb_scatter(const float2* f, float* out, unsigned b, unsigned H,
                                      unsigned W, unsigned D, float s) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x, hw = (u64)H * W;
    if (t >= (u64)b * hw * D) return;
    unsigned d = (unsigned)(t % D);
    u64 p = t / D;
    unsigned xx = (unsigned)(p % W), y = (unsigned)((p / W) % H);
    u64 item = p / hw;
    u64 q = (u64)((y + H - H / 2) % H) * W + (xx + W - W / 2) % W;
    float2 v = f[(item * D + d) * hw + q];
    u64 o = (item * 2 * hw + (u64)y * W + xx) * D + d;
    out[o] = rt_canon(v.x * s);
    out[o + hw * D] = rt_canon(v.y * s);
}
