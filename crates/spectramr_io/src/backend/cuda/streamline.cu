// kernels/streamline.rs on CUDA: a thread follows one streamline to its end.

#define SL_REST 1e-12
#define SL_FLAT 1e-6

// `rate` and `next` are (cell, axis, side), `place` (axis, start). A cell behind a face is -1 at a wall
// and -2 where the streamlines are done.
extern "C" __global__ void sl_follow(const double* rate, const long long* next,
                                     const long long* cell, const double* place, double* out,
                                     unsigned int starts, unsigned int most) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= starts) return;
    long long at = cell[i];
    double p[3] = {place[i], place[(size_t)starts + i], place[2 * (size_t)starts + i]};
    double passed = 0.0, way = RT_INF_D;
    for (unsigned int step = 0; step < most; ++step) {
        const double* faces = rate + 6 * at;
        double first = RT_INF_D, here[3], slope[3];
        int axis = 0;
        for (int a = 0; a < 3; ++a) {
            double low = faces[2 * a], high = faces[2 * a + 1];
            slope[a] = high - low;
            here[a] = low + slope[a] * p[a];
            bool up = here[a] > 0.0;
            double goal = up ? high : low, edge = up ? 1.0 : 0.0;
            if (!(goal * here[a] > 0.0 && fabs(here[a]) > SL_REST)) continue;
            double ratio = slope[a] * (edge - p[a]) / here[a];
            double time = fabs(ratio) < SL_FLAT
                              ? (edge - p[a]) / here[a] * (1.0 - ratio / 2.0)
                              : log1p(fmax(ratio, -1.0 + 1e-15)) / slope[a];
            if (time < first) {
                first = time;
                axis = a;
            }
        }
        if (isinf(first)) break;
        int side = here[axis] > 0.0;
        long long on = next[6 * at + 2 * axis + side];
        passed += first;
        if (on == -2) way = passed;
        if (on < 0) break;
        at = on;
        for (int a = 0; a < 3; ++a) {
            double grown = slope[a] * first;
            double moved = fabs(grown) < SL_FLAT ? here[a] * first * (1.0 + grown / 2.0)
                                                 : here[a] * expm1(grown) / slope[a];
            p[a] = fmin(fmax(p[a] + moved, 0.0), 1.0);
        }
        p[axis] = 1.0 - side;
    }
    out[i] = way;
}
