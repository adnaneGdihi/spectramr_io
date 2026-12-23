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

// z of every (item, segment, coil), over its largest magnitude, centred in n zeros.
extern "C" __global__ void gh_cross_padded(const float2* ref, const double* table, float2* out,
                                           unsigned h, unsigned fits, unsigned L, unsigned w,
                                           unsigned n, unsigned items) {
    ULL fit = (ULL)blockIdx.x * blockDim.x + threadIdx.x;
    if (fit >= (ULL)fits * items) return;
    const float2* lines = ref + fit * L * w;
    const double* polarity = table + 2 * h;
    double peak = 0.0;
    for (unsigned x = 0; x < w; x++) {
        double2 z = gh_cross(lines, polarity, L, w, x);
        peak = fmax(peak, fmax(fabs(z.x), fabs(z.y)));
    }
    double scale = peak > 0.0 ? 1.0 / peak : 0.0;
    float2* o = out + fit * n;
    for (unsigned k = 0; k < n; k++) o[k] = make_float2(0.f, 0.f);
    for (unsigned x = 0; x < w; x++) {
        double2 z = gh_cross(lines, polarity, L, w, x);
        o[n / 2 - w / 2 + x] = make_float2((float)(z.x * scale), (float)(z.y * scale));
    }
}

// One thread fits one (item, segment, coil): the peak of its spectrum, then one step.
extern "C" __global__ void gh_fit(const float2* ref, const double* table, const float2* spectrum,
                                  float2* phasor, float2* offsets, float2* slopes,
                                  float2* residuals, float2* valids, float2* dead, unsigned h,
                                  unsigned fits, unsigned coils, unsigned L, unsigned w,
                                  unsigned n_bins, unsigned items) {
    ULL n = (ULL)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (ULL)fits * items) return;
    const double* polarity = table + 2 * h;
    const float2* lines = ref + n * L * w;
    double centre = (double)(w / 2);
    const float2* bins = spectrum + n * n_bins;
    unsigned peak = 0;
    double best = -1.0;
    for (unsigned k = 0; k < n_bins; k++) {
        double p = (double)bins[k].x * bins[k].x + (double)bins[k].y * bins[k].y;
        if (p > best) {
            best = p;
            peak = k;
        }
    }
    double slope = GH_TAU * ((double)peak - (double)(n_bins / 2)) / (double)n_bins;
    double offset = atan2((double)bins[peak].y, (double)bins[peak].x);
    // A segment is dead when its reference is zero in every coil.
    const float2* segment = ref + (n / coils) * coils * L * w;
    bool silent = true;
    for (ULL i = 0; silent && i < (ULL)coils * L * w; i++)
        silent = segment[i].x == 0.f && segment[i].y == 0.f;
    dead[n] = make_float2(silent ? 1.f : 0.f, 0.f);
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
        offset = gh_wrap(offset);
        residual = sqrt(squares / s0);
    } else {
        offset = slope = nan("");
    }
    for (unsigned x = 0; x < w; x++) {
        double s = 0.0, c = 1.0;
        if (valid) sincos(-(offset + slope * ((double)x - centre)), &s, &c);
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

// Line `row` of every (item, coil) of negative polarity times its segment's phasor.
extern "C" __global__ void gh_apply(float2* y, const double* table, const float2* phasor,
                                    unsigned h, unsigned segments, unsigned coils, unsigned w,
                                    unsigned items) {
    ULL hw = (ULL)h * w, e = SV_E;
    if (e >= coils * hw) return;
    unsigned coil = (unsigned)(e / hw), row = (unsigned)((e % hw) / w), x = (unsigned)(e % w);
    if (table[row] > 0.0) return;
    unsigned segment = (unsigned)table[h + row];
    SV_ITEMS(it, items) {
        float2 p = phasor[(((ULL)it * segments + segment) * coils + coil) * w + x];
        ULL at = (ULL)it * coils * hw + e;
        y[at] = cmul(y[at], p);
    }
}
