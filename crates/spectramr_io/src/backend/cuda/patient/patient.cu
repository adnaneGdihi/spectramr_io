// The patient twin's sampler on the device: patient/shape.rs::Scene::eval and patient/render.rs
// over the same flat scene rows, in float64 with the host's operation order. Folded boundaries
// call CUDA's sin, cos, atan2 and pow, which may differ from the host's libm in the last ulp.
#define PT_MAXC 5
#define PT_CON 11
#define PT_HEAD 5
#define PT_ROW (PT_HEAD + PT_MAXC * PT_CON)
#define PT_TISSUES 57
#define PT_COLS 7
#define PT_SCENE 15

// patient/shape.rs::holds_in_space: `d` from the first point of the constraint.
__device__ bool pt_holds_in_space(const double* k, double d0, double d1, double d2) {
    if (k[0] == 6.0) {
        double x = -k[7], y = -k[8], z = -k[9];
        double w = sqrt(fmax(1.0 - (x * x + y * y + z * z), 0.0));
        double s0 = y * d2 - z * d1 + w * d0, s1 = z * d0 - x * d2 + w * d1,
               s2 = x * d1 - y * d0 + w * d2;
        double u = (d0 + 2.0 * (y * s2 - z * s1)) / k[4];
        double v = (d1 + 2.0 * (z * s0 - x * s2)) / k[5];
        double t = (d2 + 2.0 * (x * s1 - y * s0)) / k[6];
        return (u * u + v * v + t * t <= 1.0) == (k[10] == 0.0);
    }
    if (k[0] == 7.0) {
        double e0 = k[4] - k[1], e1 = k[5] - k[2], e2 = k[6] - k[3];
        double size = e0 * e0 + e1 * e1 + e2 * e2;
        double t = size > 0.0 ? fmin(fmax((d0 * e0 + d1 * e1 + d2 * e2) / size, 0.0), 1.0) : 0.0;
        double o0 = d0 - t * e0, o1 = d1 - t * e1, o2 = d2 - t * e2;
        double r = k[7] + t * (k[8] - k[7]);
        return o0 * o0 + o1 * o1 + o2 * o2 <= r * r;
    }
    double w = d2 / 100.0;
    double ax = k[4] * (1.0 + w * (k[6] + w * k[7]));
    double ay = k[5] * (1.0 + w * (k[8] + w * k[9]));
    if (ax <= 0.0 || ay <= 0.0) return false;
    double u = d0 / ax, v = d1 / ay;
    if (k[10] == 2.0) return u * u + v * v <= 1.0;
    return pow(fabs(u), k[10]) + pow(fabs(v), k[10]) <= 1.0;
}

// patient/cleft.rs: the waves and holds.
#define PT_WAVES 9
__constant__ double pt_waves[PT_WAVES][4] = {
    {0.3027, 0.128, 0.9444, 1.0},
    {-0.5208, 0.1852, 0.8333, 3.7},
    {0.324, -0.6111, 0.7222, 2.3},
    {0.199, 0.7661, 0.6111, 5.1},
    {-0.7267, -0.471, 0.5, 4.4},
    {0.9085, -0.1527, 0.3889, 7.9},
    {-0.591, 0.7574, 0.2778, 6.2},
    {-0.0778, -0.9829, 0.1667, 9.6},
    {0.7305, 0.6807, 0.0556, 8.3},
};

__device__ bool pt_holds_cleft(const double* k, double d0, double d1, double d2) {
    double u0 = d0 / k[4], u1 = d1 / k[5], u2 = d2 / k[6];
    double r2 = u0 * u0 + u1 * u1 + u2 * u2;
    if (r2 > 1.0) return false;
    if (r2 < 1e-6) return true;
    double r = sqrt(r2);
    double below = sqrt(d0 * d0 + d1 * d1 + d2 * d2) * (1.0 / r - 1.0);
    if (below >= k[10]) return true;
    double n0 = u0 / r, n1 = u1 / r, n2 = u2 / r;
    double swell = 0.72 + (1.0 - 0.72) * sin(4.0 * n0 + 3.0 * n1 - 5.0 * n2 + k[8]);
    if (below >= k[10] * swell) return true;
    double sum = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0;
    for (int i = 0; i < PT_WAVES; ++i) {
        const double* w = pt_waves[i];
        double at = k[7] * (n0 * w[0] + n1 * w[1] + n2 * w[2]) + w[3] * k[8], sn, cs;
        sincos(at, &sn, &cs);
        sum += cs;
        g0 -= sn * w[0];
        g1 -= sn * w[1];
        g2 -= sn * w[2];
    }
    double out = g0 * n0 + g1 * n1 + g2 * n2;
    double s0 = (g0 - out * n0) / k[4], s1 = (g1 - out * n1) / k[5], s2 = (g2 - out * n2) / k[6];
    double steep = k[7] / r * sqrt(s0 * s0 + s1 * s1 + s2 * s2);
    return fabs(sum) >= k[9] * steep;
}

__device__ bool pt_holds(const double* k, double px, double py, double pz) {
    if (k[0] == 2.0) return k[1] * px + k[2] * py <= k[3];
    if (k[0] == 9.0) return k[1] * px + k[2] * py + k[3] * pz <= k[4];
    if (k[0] == 10.0) return pt_holds_cleft(k, px - k[1], py - k[2], pz - k[3]);
    if (k[0] >= 6.0) return pt_holds_in_space(k, px - k[1], py - k[2], pz - k[3]);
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

// `nscene` scenes of ny x nx cells with one table; a head is the warp and the height of a scene, its
// step and origin along y and x, its first row and their count, and the change of the x origin and
// step from one line of cells to the next. Maps are (scene, 6, ny, nx), labels (scene, ny, nx).
extern "C" __global__ void pt_render(const double* rows, unsigned nrow, const double* heads,
                                     unsigned nscene, const float* table, unsigned ny, unsigned nx,
                                     float* maps, unsigned char* labels) {
    unsigned long long n = (unsigned long long)ny * nx;
    unsigned long long at_cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at_cell >= n * nscene) return;
    unsigned long long scene = at_cell / n, i = at_cell % n;
    const double* head = heads + scene * PT_SCENE;
    const double cx = head[0], cy = head[1], cz = head[2], radius = head[3], amp = head[4],
                 width = head[5], zmm = head[6], sy = head[7], sx = head[8], oy = head[9],
                 ox = head[10];
    const unsigned first = (unsigned)head[11];
    const unsigned last = (unsigned)fmin(head[11] + head[12], (double)nrow);
    maps += scene * 6 * n;
    labels += scene * n;
    double down = (double)(i / nx);
    double p[3] = {ox + down * head[13] + ((double)(i % nx) + 0.5) * (sx + down * head[14]),
                   oy + (down + 0.5) * sy, zmm};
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
    for (unsigned k = first; k < last; ++k) {
        const double* row = rows + (unsigned long long)k * PT_ROW;
        unsigned long long over = (unsigned long long)row[2] | (unsigned long long)row[3] << 32;
        if ((over & (1ull << tissue)) == 0) continue;
        const double* at = row[1] < 0.0 ? q : p;
        unsigned nc = (unsigned)row[4];
        bool in = true;
        for (unsigned c = 0; c < nc && in; ++c)
            in = pt_holds(row + PT_HEAD + c * PT_CON, at[0], at[1], at[2]);
        if (!in) continue;
        if (row[0] >= 0.0) tissue = (unsigned)row[0];
        if (row[1] >= 0.0) state = (unsigned)row[1];
    }
    const float* m = table + (unsigned long long)(state * PT_TISSUES + tissue) * PT_COLS;
    const int cols[6] = {0, 1, 2, 3, 4, 6};
    for (int plane = 0; plane < 6; ++plane) maps[plane * n + i] = m[cols[plane]];
    labels[i] = (unsigned char)m[5];
}
