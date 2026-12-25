// Explicit steps of the tumour growth PDE on a float32 (nz, ny, nx) density, in the operation order
// of python/spectramr_io/growth_step.py::advance_torch (no FMA). cy, cx, cz are the face
// coefficients D / h^2; a closed face holds 0 and the grid's own border has none.
extern "C" __global__ void gr_plane(const float* u, float* out, const float* cy, const float* cx,
                                    unsigned nz, unsigned ny, unsigned nx, float dt, float rho,
                                    unsigned kill, float gain, float crowding) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)nz * ny * nx) return;
    unsigned x = i % nx, y = (i / nx) % ny;
    unsigned long long z = i / ((unsigned long long)ny * nx);
    float v = u[i];
    float du = kill ? 0.0f : rho * v * (1.0f - v);
    if (y + 1 < ny) du += cy[(z * (ny - 1) + y) * nx + x] * (u[i + nx] - v);
    if (y > 0) du -= cy[(z * (ny - 1) + y - 1) * nx + x] * (v - u[i - nx]);
    if (x + 1 < nx) du += cx[(z * ny + y) * (nx - 1) + x] * (u[i + 1] - v);
    if (x > 0) du -= cx[(z * ny + y) * (nx - 1) + x - 1] * (v - u[i - 1]);
    float w = v + dt * du;
    out[i] = kill ? w * gain / (1.0f + crowding * w) : w;
}

extern "C" __global__ void gr_layers(const float* u, float* out, const float* cz, unsigned nz,
                                     unsigned ny, unsigned nx, float dt) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long plane = (unsigned long long)ny * nx;
    if (i >= nz * plane) return;
    unsigned long long z = i / plane;
    float v = u[i];
    float du = 0.0f;
    if (z + 1 < nz) du += cz[i] * (u[i + plane] - v);
    if (z > 0) du -= cz[i - plane] * (v - u[i - plane]);
    out[i] = v + dt * du;
}
