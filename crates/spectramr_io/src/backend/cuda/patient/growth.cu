// Explicit steps of the tumour growth PDE on a float32 (nz, ny, nx) density, in the operation order
// of python/spectramr_io/growth_step.py::advance_torch (no FMA). cy, cx, cz are the face
// coefficients D / h^2; a closed face holds 0 and the grid's own border has none.

// du plus the in-plane flux into cell i from its four faces.
__device__ inline float gr_flux(float du, const float* u, const float* cy, const float* cx,
                                unsigned long long i, unsigned ny, unsigned nx) {
    unsigned x = i % nx, y = (i / nx) % ny;
    unsigned long long z = i / ((unsigned long long)ny * nx);
    float v = u[i];
    if (y + 1 < ny) du += cy[(z * (ny - 1) + y) * nx + x] * (u[i + nx] - v);
    if (y > 0) du -= cy[(z * (ny - 1) + y - 1) * nx + x] * (v - u[i - nx]);
    if (x + 1 < nx) du += cx[(z * ny + y) * (nx - 1) + x] * (u[i + 1] - v);
    if (x > 0) du -= cx[(z * ny + y) * (nx - 1) + x - 1] * (v - u[i - 1]);
    return du;
}

extern "C" __global__ void gr_plane(const float* u, float* out, const float* cy, const float* cx,
                                    unsigned nz, unsigned ny, unsigned nx, float dt, float rho,
                                    unsigned kill, float gain, float crowding) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nz * ny * nx) return;
    float v = u[i];
    float du = gr_flux(kill ? 0.0f : rho * v * (1.0f - v), u, cy, cx, i, ny, nx);
    float w = v + dt * du;
    out[i] = kill ? w * gain / (1.0f + crowding * w) : w;
}

// gr_plane with the rate of every cell, rate + rate_u u (rate_u may be null), and under treatment
// the gain and crowding of every cell (null without).
extern "C" __global__ void gr_plane_fields(const float* u, float* out, const float* cy,
                                           const float* cx, unsigned nz, unsigned ny, unsigned nx,
                                           float dt, const float* rate, const float* rate_u,
                                           unsigned kill, const float* gain,
                                           const float* crowding) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nz * ny * nx) return;
    float v = u[i];
    float r = rate_u ? rate[i] + rate_u[i] * v : rate[i];
    float du = gr_flux(kill ? 0.0f : r * v * (1.0f - v), u, cy, cx, i, ny, nx);
    float w = v + dt * du;
    out[i] = kill ? w * gain[i] / (1.0f + crowding[i] * w) : w;
}

// The value at density v of a table of n >= 2 equally spaced densities from 0 to 1.
__device__ inline float gr_table(const float* t, unsigned n, float v) {
    float at = v * (float)(n - 1);
    int i = (int)at;
    if (i < 0) i = 0;
    if (i > (int)n - 2) i = (int)n - 2;
    float low = t[i];
    return low + (at - (float)i) * (t[i + 1] - low);
}

// gr_plane_fields with the rate multiplied by f(u) and the flux of a face by g(mean u of the face);
// u is clamped to [0, 1] and multiplied by gain.
extern "C" __global__ void gr_plane_law(const float* u, float* out, const float* cy,
                                        const float* cx, unsigned nz, unsigned ny, unsigned nx,
                                        float dt, const float* rate, const float* rate_u,
                                        const float* f, const float* g, unsigned n, float gain) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nz * ny * nx) return;
    unsigned x = i % nx, y = (i / nx) % ny;
    unsigned long long z = i / ((unsigned long long)ny * nx);
    float v = u[i];
    float r = rate_u ? rate[i] + rate_u[i] * v : rate[i];
    float du = r * v * (1.0f - v) * gr_table(f, n, v);
    if (y + 1 < ny)
        du += cy[(z * (ny - 1) + y) * nx + x] * (u[i + nx] - v) *
              gr_table(g, n, (u[i + nx] + v) * 0.5f);
    if (y > 0)
        du -= cy[(z * (ny - 1) + y - 1) * nx + x] * (v - u[i - nx]) *
              gr_table(g, n, (v + u[i - nx]) * 0.5f);
    if (x + 1 < nx)
        du += cx[(z * ny + y) * (nx - 1) + x] * (u[i + 1] - v) *
              gr_table(g, n, (u[i + 1] + v) * 0.5f);
    if (x > 0)
        du -= cx[(z * ny + y) * (nx - 1) + x - 1] * (v - u[i - 1]) *
              gr_table(g, n, (v + u[i - 1]) * 0.5f);
    float w = v + dt * du;
    out[i] = (w < 0.0f ? 0.0f : w > 1.0f ? 1.0f : w) * gain;
}

// The flux through z; g (n values, may be null) multiplies a face by g(mean u of the face).
extern "C" __global__ void gr_layers(const float* u, float* out, const float* cz, unsigned nz,
                                     unsigned ny, unsigned nx, float dt, const float* g,
                                     unsigned n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long plane = (unsigned long long)ny * nx;
    if (i >= nz * plane) return;
    unsigned long long z = i / plane;
    float v = u[i];
    float du = 0.0f;
    if (z + 1 < nz)
        du += cz[i] * (u[i + plane] - v) * (g ? gr_table(g, n, (u[i + plane] + v) * 0.5f) : 1.0f);
    if (z > 0)
        du -= cz[i - plane] * (v - u[i - plane]) *
              (g ? gr_table(g, n, (v + u[i - plane]) * 0.5f) : 1.0f);
    out[i] = v + dt * du;
}
