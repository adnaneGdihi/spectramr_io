// kernels/saturation/{series,action}.rs: a train of shaped pulses acting on one state. The loops over
// the solutes are unrolled for their number S, so that a state stays in registers.

#define SA_ORDERS 160
#define SA_MOST_TURN 48.0
#define SA_MOST_CANCEL 8.0
#define SA_TRAIN_ERROR 1e-9
#define SA_RESIDUAL 1e-10
// Values of a longitudinal state.
#define SA_STATE (SA_POOLS + 2)

struct SaFull {
    double w[3], bound, one, l[3][SA_SOLUTES];
};

struct SaSeries {
    double scale, water[2], turn, bound, one, to_bound, from_bound, source[2];
    double across[SA_SOLUTES], along[SA_SOLUTES], turns[SA_SOLUTES], to[SA_SOLUTES],
        from[SA_SOLUTES], sources[SA_SOLUTES];
    double absorbs, field, cosine, sine;
    const double* c;  // coefficients, `w` apart
    sa_u32 w, orders, parts;
};

// series.rs chebyshev; c[k * w].
__device__ sa_u32 sa_chebyshev(double turn, double damp, double reach, double error, double* c,
                               sa_u32 w) {
    double x = turn > 1e-6 ? turn : 1e-6, above = 0.0, here = 1e-200, sum = 0.0;
    for (int k = SA_ORDERS - 1; k >= 0; --k) {
        c[(size_t)k * w] = here;
        sum += k == 0 ? here : (k % 2 == 0 ? 2.0 * here : 0.0);
        double below = 2.0 * k / x * here - above;
        above = here;
        here = below;
        if (fabs(here) > 1e150) {
            for (int q = k; q < SA_ORDERS; ++q) c[(size_t)q * w] *= 1e-250;
            above *= 1e-250;
            here *= 1e-250;
            sum *= 1e-250;
        }
    }
    double scale = exp(-damp) / sum;
    for (int k = 0; k < SA_ORDERS; ++k) c[(size_t)k * w] *= k == 0 ? scale : 2.0 * scale;
    int last = SA_ORDERS;
    double left = 0.0, power = 1.0, down = 1.0 / reach;
    for (int k = 1; k < SA_ORDERS; ++k) power *= reach;
    for (; last > 2; --last, power *= down) {
        left += fabs(c[(size_t)(last - 1) * w]) * power;
        if (left > error) break;
    }
    // Even, for sa_steps takes two at a time.
    return (sa_u32)(last + last % 2);
}

__device__ void sa_series(const SaCell& c, const double* head, const double* pulse,
                          const double* image, double* coef, sa_u32 w, SaSeries& o) {
    double offset = image[0] * SA_GAMMA * c.field, line = SA_TAU * (c.line_hz - offset), top = 0.0;
    for (sa_u32 k = 0; k < (sa_u32)head[2]; ++k) top = fmax(top, fabs(pulse[k]));
    o.field = SA_TAU * SA_GAMMA * image[1] * c.b1;
    double peak = fabs(o.field) * top;
    double br = c.ratio[c.s], bk = c.rate[c.s], b1 = c.pr1[c.s];
    o.absorbs = br > 0.0 ? SA_PI * sa_lineshape(c.kind, c.table, offset - c.line_hz - c.bound_hz,
                                               c.bound_t2)
                         : 0.0;
    double given = 0.0, mixed = 0.0;
    for (sa_u32 i = 0; i <= c.s; ++i) {
        given += c.ratio[i] * c.rate[i];
        mixed += sqrt(c.ratio[i]) * c.rate[i];
    }
    double decay = fmax(c.r2, c.r1) + given + mixed, span = fabs(line);
    decay = fmax(decay, b1 + bk * (1.0 + sqrt(br)) + o.absorbs * peak * peak);
    double source = c.r1 + b1 * sqrt(br);
    for (sa_u32 i = 0; i < c.s; ++i) {
        const double* p = c.solute + 3 * i;
        decay = fmax(decay, fmax(c.pr1[i], 1.0 / p[2]) + c.rate[i] * (1.0 + sqrt(c.ratio[i])));
        span = fmax(span, fabs(line + SA_TAU * p[0] * SA_GAMMA * c.field));
        source += c.pr1[i] * sqrt(c.ratio[i]);
    }
    double damp = 0.5 * (decay + source), high = sqrt(span * span + peak * peak) + 0.5 * source;
    span = fmax(high, damp);
    double p = damp / span, q = high / span, u = p * p - q * q + 1.0, v = 2.0 * p * q;
    double size = sqrt(u * u + v * v);
    double re = p + sqrt(fmax(0.5 * (size + u), 0.0)), im = q + sqrt(fmax(0.5 * (size - u), 0.0));
    double reach = sqrt(re * re + im * im);
    double excess = 0.5 * (reach - 1.0 / reach) * span - damp, h = head[8];
    double parts = fmax(ceil(fmax(h * span / SA_MOST_TURN, h * excess / SA_MOST_CANCEL)), 1.0);
    double steps = head[5] * head[2] * parts, part = h / parts;
    o.c = coef;
    o.w = w;
    o.parts = (sa_u32)parts;
    o.orders = sa_chebyshev(part * span, part * damp, reach, SA_TRAIN_ERROR / steps, coef, w);
    double k = 2.0 / span;
    o.scale = k;
    o.water[0] = k * (damp - c.r2 - given + br * bk);
    o.water[1] = k * (damp - c.r1 - given);
    o.turn = k * line;
    o.bound = k * (damp - b1 - bk);
    o.one = k * damp;
    o.to_bound = k * br * bk;
    o.from_bound = k * bk;
    o.source[0] = k * c.r1;
    o.source[1] = k * b1 * br;
    for (sa_u32 i = c.s; i < SA_SOLUTES; ++i)
        o.across[i] = o.along[i] = o.turns[i] = o.to[i] = o.from[i] = o.sources[i] = 0.0;
    for (sa_u32 i = 0; i < c.s; ++i) {
        const double* l = c.solute + 3 * i;
        o.across[i] = k * (damp - 1.0 / l[2] - c.rate[i]);
        o.along[i] = k * (damp - c.pr1[i] - c.rate[i]);
        o.turns[i] = k * (line + SA_TAU * l[0] * SA_GAMMA * c.field);
        o.to[i] = k * c.ratio[i] * c.rate[i];
        o.from[i] = k * c.rate[i];
        o.sources[i] = k * c.pr1[i] * c.ratio[i];
    }
    o.cosine = cos(line * head[9]);
    o.sine = sin(line * head[9]);
}

// p = half 2 M u + p; u's share c of the sum s.
template <int S>
__device__ __forceinline__ void sa_order(const SaSeries& a, double w, double bound, double half,
                                         const SaFull& u, SaFull& p, double c, SaFull& s) {
    double ix = 0.0, iy = 0.0, iz = 0.0;
#pragma unroll
    for (int i = 0; i < S; ++i) {
        double x = u.l[0][i], y = u.l[1][i], z = u.l[2][i], to = a.to[i], from = a.from[i];
        double across = a.across[i], turns = a.turns[i];
        p.l[0][i] += half * (across * x - turns * y + to * u.w[0]);
        p.l[1][i] += half * (across * y + turns * x - w * z + to * u.w[1]);
        p.l[2][i] += half * (a.along[i] * z + w * y + to * u.w[2] + a.sources[i] * u.one);
        ix += from * x;
        iy += from * y;
        iz += from * z;
    }
    p.w[0] += half * (a.water[0] * u.w[0] - a.turn * u.w[1] + ix);
    p.w[1] += half * (a.water[0] * u.w[1] + a.turn * u.w[0] - w * u.w[2] + iy);
    p.w[2] += half * (a.water[1] * u.w[2] + w * u.w[1] + iz + a.from_bound * u.bound +
                      a.source[0] * u.one);
    p.bound += half * (bound * u.bound + a.to_bound * u.w[2] + a.source[1] * u.one);
    p.one += half * a.one * u.one;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        s.w[d] += c * p.w[d];
#pragma unroll
        for (int i = 0; i < S; ++i) s.l[d][i] += c * p.l[d][i];
    }
    s.bound += c * p.bound;
    s.one += c * p.one;
}

template <int S>
__device__ __forceinline__ void sa_blank(SaFull& u) {
    u.bound = u.one = 0.0;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        u.w[d] = 0.0;
#pragma unroll
        for (int i = 0; i < S; ++i) u.l[d][i] = 0.0;
    }
}

// sum after one pulse.
template <int S>
__device__ __noinline__ void sa_steps(const SaSeries& a, const double* pulse, sa_u32 steps,
                                      SaFull& io) {
    SaFull sum = io;
    for (sa_u32 k = 0; k < steps * a.parts; ++k) {
        double w1 = a.field * pulse[k / a.parts], w = a.scale * w1;
        double bound = a.bound - a.scale * a.absorbs * w1 * w1;
        SaFull old = sum, now, start = sum;
        sa_blank<S>(now);
        sa_blank<S>(sum);
        // c_0 U_0 + c_1 U_1.
        double c0 = a.c[0];
        sa_order<S>(a, w, bound, 0.5, start, now, a.c[a.w], sum);
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            sum.w[d] += c0 * start.w[d];
#pragma unroll
            for (int i = 0; i < S; ++i) sum.l[d][i] += c0 * start.l[d][i];
        }
        sum.bound += c0 * start.bound;
        sum.one += c0 * start.one;
        for (sa_u32 j = 2; j < a.orders; j += 2) {
            sa_order<S>(a, w, bound, 1.0, now, old, a.c[(size_t)j * a.w], sum);
            sa_order<S>(a, w, bound, 1.0, old, now, a.c[(size_t)(j + 1) * a.w], sum);
        }
    }
    io = sum;
}

__device__ void sa_pulse(sa_u32 s, const SaSeries& a, const double* pulse, sa_u32 steps, SaFull& u) {
    // Every size takes a second to compile, so the others run as the next one with empty lines.
    if (s <= 1) sa_steps<1>(a, pulse, steps, u);
    else if (s <= 4) sa_steps<4>(a, pulse, steps, u);
    else if (s <= 7) sa_steps<7>(a, pulse, steps, u);
    else sa_steps<SA_SOLUTES>(a, pulse, steps, u);
}

// Gap::new: the transverse map into f[0], the longitudinal one into along; r are six reduced ones.
__device__ SaMat sa_gap(const SaCell& c, double gap, const SaMat* f, const SaMat* r, SaMat along) {
    sa_u32 m = c.s + 1;
    sa_zero(f[0]);
    for (sa_u32 part = 0; part <= m; part += m) {
        f[0].at(part, part) = -c.r2;
        for (sa_u32 i = 0; i < c.s; ++i) {
            sa_u32 at = part + i + 1;
            double to = c.ratio[i] * c.rate[i];
            double shift = SA_TAU * c.solute[3 * i] * SA_GAMMA * c.field;
            f[0].at(part, part) -= to;
            f[0].at(part, at) = c.rate[i];
            f[0].at(at, part) = to;
            f[0].at(at, at) = -c.rate[i] - 1.0 / c.solute[3 * i + 2];
            f[0].at(at, m - part + i + 1) = part == 0 ? -shift : shift;
        }
    }
    sa_free(c, r[0]);
    sa_copy(along, sa_exp(r, gap));
    return sa_exp(f, gap);
}

// action.rs train: v, spoiled before and after.
__device__ void sa_act(sa_u32 s, const SaSeries& a, const double* head, const double* pulse,
                       SaMat across, SaMat along, double* v) {
    SaFull u;
    u.w[0] = u.w[1] = 0.0;
    u.w[2] = v[0];
    u.bound = v[s + 1];
    u.one = v[s + 2];
    for (sa_u32 i = 0; i < SA_SOLUTES; ++i) {
        u.l[0][i] = u.l[1][i] = 0.0;
        u.l[2][i] = i < s ? v[i + 1] : 0.0;
    }
    for (sa_u32 p = 0; p < (sa_u32)head[5]; ++p) {
        if (p > 0) {
            double t[2 * SA_POOLS], z[SA_STATE];
            sa_u32 m = s + 1;
            z[0] = u.w[2];
            z[m] = u.bound;
            z[m + 1] = u.one;
            for (sa_u32 i = 0; i < m; ++i) {
                double re = 0.0, im = 0.0;
                for (sa_u32 j = 0; j < 2 * m; ++j) {
                    double b = j % m == 0 ? u.w[j / m] : u.l[j / m][j % m - 1];
                    re += across.at(i, j) * b;
                    im += across.at(m + i, j) * b;
                }
                t[i] = a.cosine * re - a.sine * im;
                t[m + i] = a.sine * re + a.cosine * im;
                if (i > 0) z[i] = u.l[2][i - 1];
            }
            sa_on(along, z);
            u.w[0] = t[0];
            u.w[1] = t[m];
            u.w[2] = z[0];
            u.bound = z[m];
            u.one = z[m + 1];
            for (sa_u32 i = 0; i < s; ++i) {
                u.l[0][i] = t[i + 1];
                u.l[1][i] = t[m + i + 1];
                u.l[2][i] = z[i + 1];
            }
        }
        sa_pulse(s, a, pulse, (sa_u32)head[2], u);
    }
    v[0] = u.w[2];
    for (sa_u32 i = 0; i < s; ++i) v[i + 1] = u.l[2][i];
    v[s + 1] = u.bound;
    v[s + 2] = u.one;
}

__device__ double sa_dot(const double* a, const double* b, sa_u32 n) {
    double s = 0.0;
    for (sa_u32 i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
