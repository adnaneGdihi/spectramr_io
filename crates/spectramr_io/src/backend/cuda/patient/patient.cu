// The patient twin's sampler on the device: patient/shape.rs::Scene::eval and patient/render.rs
// over the same flat scene rows, in float64 with the host's operation order. Folded boundaries
// call CUDA's sin, cos, atan2 and pow, which may differ from the host's libm in the last ulp.
#define PT_MAXC 5
#define PT_CON 11
#define PT_ROW (4 + PT_MAXC * PT_CON)
#define PT_TISSUES 43
#define PT_COLS 7

__device__ bool pt_holds(const double* k, double px, double py, double pz) {
    if (k[0] == 2.0) return k[1] * px + k[2] * py <= k[3];
    double dx = px - k[1], dy = py - k[2], z = (pz - k[3]) / k[6];
    if (k[0] == 3.0) {
        double u = dx / k[4], v = dy / k[5];
        double th = atan2(v, u);
        double w = cos(k[8] * th + k[9] + 0.8 * sin(3.0 * th + k[9]));
        double fold = pow(0.5 * (1.0 + w), k[10]);
        double edge = 1.0 - k[7] * fold;
        return u * u + v * v + z * z <= edge * edge;
    }
    if (k[0] == 5.0) {
        double u = dx / k[4], v = dy / k[5];
        double th = atan2(v, u);
        double bend = 1.6 * sin(2.0 * th + k[9] + 4.0 * z) + 1.1 * sin(5.0 * th - k[9] + 7.0 * z);
        double along = k[8] * th + k[9] + bend;
        double fold = pow(0.5 * (1.0 + cos(along)), k[10]);
        double small = pow(0.5 * (1.0 + cos(2.0 * along + 2.0 * z)), k[10]);
        double deep = 0.7 + 0.3 * sin(3.0 * th + 5.0 * z - k[9]);
        double edge = 1.0 - k[7] * fmax(deep * fold, 0.45 * small);
        return u * u + v * v + z * z <= edge * edge;
    }
    if (k[0] == 4.0) {
        const double pi = 3.14159265358979323846;
        double square = k[4];
        if (k[5] != 0.0 || k[7] != 0.0) {
            double off = atan2(dy, dx) - k[8];
            off = fabs(off - 2.0 * pi * round(off / (2.0 * pi)));
            double w = off <= k[9] ? 1.0
                       : off >= k[9] + k[10] ? 0.0
                                             : 0.5 * (1.0 + cos(pi * (off - k[9]) / k[10]));
            square += w * (k[5] + w * k[7]);
        }
        return dx * dx + dy * dy <= square * (1.0 - z * z);
    }
    double u = (dx * k[7] + dy * k[8]) / k[4];
    double v = (dy * k[7] - dx * k[8]) / k[5];
    return (u * u + v * v + z * z <= 1.0) == (k[0] == 0.0);
}

// `nscene` scenes of `nrow` rows each on one grid with one table; a head is the warp and the height
// of a scene. Maps are (scene, 6, ny, nx), labels (scene, ny, nx).
extern "C" __global__ void pt_render(const double* rows, unsigned nrow, const double* heads,
                                     unsigned nscene, const float* table, unsigned ny, unsigned nx,
                                     double sy, double sx, double oy, double ox, float* maps,
                                     unsigned char* labels) {
    unsigned long long n = (unsigned long long)ny * nx;
    unsigned long long at_cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at_cell >= n * nscene) return;
    unsigned long long scene = at_cell / n, i = at_cell % n;
    const double* head = heads + scene * 7;
    const double cx = head[0], cy = head[1], cz = head[2], radius = head[3], amp = head[4],
                 width = head[5], zmm = head[6];
    rows += scene * nrow * PT_ROW;
    maps += scene * 6 * n;
    labels += scene * n;
    double p[3] = {ox + ((double)(i % nx) + 0.5) * sx, oy + ((double)(i / nx) + 0.5) * sy, zmm};
    double q[3] = {p[0], p[1], p[2]};
    if (amp != 0.0) {
        double d0 = p[0] - cx, d1 = p[1] - cy, d2 = p[2] - cz;
        double r = sqrt(d0 * d0 + d1 * d1 + d2 * d2);
        double u = 0.0;
        if (r < radius) {
            u = amp * r / radius;
        } else if (r < radius + width) {
            double t = 1.0 - (r - radius) / width;
            u = amp * t * t;
        }
        if (u != 0.0) {
            q[0] = p[0] - d0 / r * u;
            q[1] = p[1] - d1 / r * u;
            q[2] = p[2] - d2 / r * u;
        }
    }
    unsigned tissue = 0, state = 0;
    for (unsigned k = 0; k < nrow; ++k) {
        const double* row = rows + (unsigned long long)k * PT_ROW;
        if (((unsigned long long)row[2] & (1ull << tissue)) == 0) continue;
        const double* at = row[1] < 0.0 ? q : p;
        unsigned nc = (unsigned)row[3];
        bool in = true;
        for (unsigned c = 0; c < nc && in; ++c)
            in = pt_holds(row + 4 + c * PT_CON, at[0], at[1], at[2]);
        if (!in) continue;
        if (row[0] >= 0.0) tissue = (unsigned)row[0];
        if (row[1] >= 0.0) state = (unsigned)row[1];
    }
    const float* m = table + (unsigned long long)(state * PT_TISSUES + tissue) * PT_COLS;
    const int cols[6] = {0, 1, 2, 3, 4, 6};
    for (int plane = 0; plane < 6; ++plane) maps[plane * n + i] = m[cols[plane]];
    labels[i] = (unsigned char)m[5];
}
