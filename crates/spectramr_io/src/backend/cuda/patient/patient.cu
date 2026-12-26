// The patient twin's sampler on the device: patient/shape.rs::Scene::eval and patient/render.rs
// over the same flat scene rows, in float64 with the host's operation order. Folded boundaries
// call CUDA's sin, cos, atan2 and pow, which may differ from the host's libm in the last ulp.
#define PT_MAXC 5
#define PT_CON 11
#define PT_ROW (4 + PT_MAXC * PT_CON)
#define PT_TISSUES 27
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
    double u = (dx * k[7] + dy * k[8]) / k[4];
    double v = (dy * k[7] - dx * k[8]) / k[5];
    return (u * u + v * v + z * z <= 1.0) == (k[0] == 0.0);
}

extern "C" __global__ void pt_render(const double* rows, unsigned nrow, double cx, double cy,
                                     double cz, double radius, double amp, double width,
                                     const float* table, unsigned ny, unsigned nx, double sy,
                                     double sx, double oy, double ox, double zmm, float* maps,
                                     unsigned char* labels) {
    unsigned long long n = (unsigned long long)ny * nx;
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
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
        if (((unsigned)row[2] & (1u << tissue)) == 0) continue;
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
