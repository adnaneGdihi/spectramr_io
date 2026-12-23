// `solvers/kspace/epi_ghost`: the arithmetic of `ghost_cpu.rs`.

#define GH_TAU 6.283185307179586476925286766559
#define GH_DETERMINED 1e-12

__device__ double gh_wrap(double v) { return v - GH_TAU * round(v / GH_TAU); }

// z(x) = conj(P+(x)) P-(x) of one coil's reference lines (L, w).
__device__ double2 gh_cross(const float2* lines, const double* polarity, unsigned L, unsigned w,
                            unsigned x) {
    double2 pos = make_double2(0.0, 0.0), neg = make_double2(0.0, 0.0);
    for (unsigned l = 0; l < L; l++) {
        float2 v = lines[(ULL)l * w + x];
        double weight = fabs(polarity[l]);  // a line's weight
        double2* sum = polarity[l] < 0.0 ? &neg : &pos;
        sum->x += weight * v.x;
        sum->y += weight * v.y;
    }
    return make_double2(pos.x * neg.x + pos.y * neg.y, pos.x * neg.y - pos.y * neg.x);
}

// arg(z exp(-i angle)).
__device__ double gh_rest(double2 z, double angle) {
    double s, c;
    sincos(angle, &s, &c);
    return atan2(z.y * c - z.x * s, z.x * c + z.y * s);
}

// The slope of one coil's z from its column steps, and in `rest` the sum of z without that slope.
__device__ double gh_linear(const float2* lines, const double* polarity, unsigned L, unsigned w,
                            double2* rest) {
    double centre = (double)(w / 2);
    double2 steps = make_double2(0.0, 0.0), last = gh_cross(lines, polarity, L, w, 0);
    for (unsigned x = 1; x < w; x++) {
        double2 z = gh_cross(lines, polarity, L, w, x);
        steps.x += z.x * last.x + z.y * last.y;
        steps.y += z.y * last.x - z.x * last.y;
        last = z;
    }
    double slope = atan2(steps.y, steps.x);
    double2 sum = make_double2(0.0, 0.0);
    for (unsigned x = 0; x < w; x++) {
        double2 z = gh_cross(lines, polarity, L, w, x);
        double s, c;
        sincos(-slope * ((double)x - centre), &s, &c);
        sum.x += z.x * c - z.y * s;
        sum.y += z.x * s + z.y * c;
    }
    *rest = sum;
    return slope;
}

// The `rest` of every (item, segment, coil), for the branch of its item.
extern "C" __global__ void gh_rests(const float2* ref, const double* table, double2* rests,
                                    unsigned h, unsigned fits, unsigned L, unsigned w,
                                    unsigned items) {
    ULL n = (ULL)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (ULL)fits * items) return;
    gh_linear(ref + n * L * w, table + 2 * h, L, w, rests + n);
}

// One thread fits one (item, segment, coil): a few passes over its columns.
extern "C" __global__ void gh_fit(const float2* ref, const double* table, const double2* rests,
                                  float2* phasor, float2* offsets, float2* slopes,
                                  float2* residuals, float2* valids, unsigned h, unsigned fits,
                                  unsigned L, unsigned w, unsigned items) {
    ULL n = (ULL)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (ULL)fits * items) return;
    const double* polarity = table + 2 * h;
    const float2* lines = ref + n * L * w;
    double centre = (double)(w / 2);
    double2 sum = make_double2(0.0, 0.0);
    for (unsigned f = 0; f < fits; f++) {
        double2 one = rests[(n / fits) * fits + f];
        sum.x += one.x;
        sum.y += one.y;
    }
    double common = atan2(sum.y, sum.x);
    double2 rest;
    double slope = gh_linear(lines, polarity, L, w, &rest);
    double offset = atan2(rest.y, rest.x);
    double s0 = 0.0, sx = 0.0, sxx = 0.0, sr = 0.0, sxr = 0.0;
    for (unsigned x = 0; x < w; x++) {
        double2 z = gh_cross(lines, polarity, L, w, x);
        double weight = hypot(z.x, z.y), at = (double)x - centre;
        double r = gh_rest(z, offset + slope * at);
        s0 += weight;
        sx += weight * at;
        sxx += weight * at * at;
        sr += weight * r;
        sxr += weight * at * r;
    }
    double det = s0 * sxx - sx * sx;
    bool valid = det > GH_DETERMINED * s0 * sxx && isfinite(det);
    double residual = nan("");
    if (valid) {
        double da = (sxx * sr - sx * sxr) / det, db = (s0 * sxr - sx * sr) / det;
        offset += da;
        slope += db;
        double squares = 0.0;
        for (unsigned x = 0; x < w; x++) {
            double2 z = gh_cross(lines, polarity, L, w, x);
            double r = gh_rest(z, offset + slope * ((double)x - centre));
            squares += hypot(z.x, z.y) * r * r;
        }
        offset = common + gh_wrap(offset - common);
        residual = sqrt(squares / s0);
    } else {
        offset = slope = nan("");
    }
    for (unsigned x = 0; x < w; x++) {
        double s = 0.0, c = 1.0;
        if (valid) sincos(0.5 * (offset + slope * ((double)x - centre)), &s, &c);
        phasor[n * w + x] = make_float2((float)c, (float)s);
    }
    offsets[n] = make_float2((float)offset, 0.f);
    slopes[n] = make_float2((float)slope, 0.f);
    residuals[n] = make_float2((float)residual, 0.f);
    valids[n] = make_float2(valid ? 1.f : 0.f, 0.f);
}

// Every item's copy of its reference.
extern "C" __global__ void gh_take(const float2* x, float2* out, unsigned lead,
                                   unsigned long long n, unsigned items) {
    ULL e = SV_E;
    if (e >= n) return;
    SV_ITEMS(it, items) out[(ULL)it * n + e] = x[(ULL)(it % lead) * n + e];
}

// Line `row` of every (item, coil) times its segment's phasor, conjugated on negative lines.
extern "C" __global__ void gh_apply(float2* y, const double* table, const float2* phasor,
                                    unsigned h, unsigned segments, unsigned coils, unsigned w,
                                    unsigned items) {
    ULL hw = (ULL)h * w, e = SV_E;
    if (e >= coils * hw) return;
    unsigned coil = (unsigned)(e / hw), row = (unsigned)((e % hw) / w), x = (unsigned)(e % w);
    float sign = table[row] > 0.0 ? 1.f : -1.f;
    unsigned segment = (unsigned)table[h + row];
    SV_ITEMS(it, items) {
        float2 p = phasor[(((ULL)it * segments + segment) * coils + coil) * w + x];
        p.y *= sign;
        ULL at = (ULL)it * coils * hw + e;
        y[at] = cmul(y[at], p);
    }
}
