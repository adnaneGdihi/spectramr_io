// The DFT of up to 16 registers, in place and in order.

__device__ __forceinline__ float2 gr_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 gr_add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 gr_sub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
// a - i b and a + i b.
__device__ __forceinline__ float2 gr_down(float2 a, float2 b) { return make_float2(a.x + b.y, a.y - b.x); }
__device__ __forceinline__ float2 gr_up(float2 a, float2 b) { return make_float2(a.x - b.y, a.y + b.x); }

// The DFT of v[0], v[S], ... in place, in order; `tw` is exp(-2 pi i k / n) and R divides n.
template <int R, int S> struct Dft;
template <int S> struct Dft<2, S> {
    __device__ __forceinline__ static void run(float2* v, const float2*, unsigned) {
        float2 a = v[0], b = v[S];
        v[0] = gr_add(a, b);
        v[S] = gr_sub(a, b);
    }
};
template <int S> struct Dft<4, S> {
    __device__ __forceinline__ static void run(float2* v, const float2*, unsigned) {
        float2 a = gr_add(v[0], v[2 * S]), b = gr_sub(v[0], v[2 * S]);
        float2 c = gr_add(v[S], v[3 * S]), d = gr_sub(v[S], v[3 * S]);
        v[0] = gr_add(a, c);
        v[S] = gr_down(b, d);
        v[2 * S] = gr_sub(a, c);
        v[3 * S] = gr_up(b, d);
    }
};
// An odd radix, from the sums and differences of v[k] and v[R - k].
template <int R, int S> struct Odd {
    __device__ __forceinline__ static void run(float2* v, const float2* tw, unsigned n) {
        const int H = (R - 1) / 2;
        float2 p[H], m[H], o = v[0], w[H];
        float2 all = o;
#pragma unroll
        for (int k = 0; k < H; ++k) {
            p[k] = gr_add(v[(k + 1) * S], v[(R - 1 - k) * S]);
            m[k] = gr_sub(v[(k + 1) * S], v[(R - 1 - k) * S]);
            w[k] = tw[(k + 1) * (n / R)];
            all = gr_add(all, p[k]);
        }
        v[0] = all;
#pragma unroll
        for (int q = 1; q <= H; ++q) {
            float2 c = o, s = make_float2(0.f, 0.f);
#pragma unroll
            for (int k = 1; k <= H; ++k) {
                int t = q * k % R;
                bool far = t > H;
                float2 u = w[(far ? R - t : t) - 1];
                float g = far ? -u.y : u.y;
                c = make_float2(fmaf(p[k - 1].x, u.x, c.x), fmaf(p[k - 1].y, u.x, c.y));
                s = make_float2(fmaf(m[k - 1].x, g, s.x), fmaf(m[k - 1].y, g, s.y));
            }
            v[q * S] = gr_up(c, s);
            v[(R - q) * S] = gr_down(c, s);
        }
    }
};
template <int S> struct Dft<3, S> : Odd<3, S> {};
template <int S> struct Dft<5, S> : Odd<5, S> {};
template <int S> struct Dft<7, S> : Odd<7, S> {};
// R = A B: B transforms of length A, twiddles, A of length B.
template <int A, int B> struct Two {
    __device__ __forceinline__ static void run(float2* v, const float2* tw, unsigned n) {
        const int R = A * B;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            Dft<A, B>::run(v + b, tw, n);
#pragma unroll
            for (int a = 1; a < A; ++a)
                if (b) v[a * B + b] = gr_mul(v[a * B + b], tw[a * b * (n / R)]);
        }
        float2 o[A * B];
#pragma unroll
        for (int a = 0; a < A; ++a) {
            Dft<B, 1>::run(v + a * B, tw, n);
#pragma unroll
            for (int b = 0; b < B; ++b) o[b * A + a] = v[a * B + b];
        }
#pragma unroll
        for (int k = 0; k < R; ++k) v[k] = o[k];
    }
};
template <> struct Dft<6, 1> : Two<2, 3> {};
template <> struct Dft<8, 1> : Two<2, 4> {};
template <> struct Dft<10, 1> : Two<2, 5> {};
template <> struct Dft<16, 1> : Two<4, 4> {};
