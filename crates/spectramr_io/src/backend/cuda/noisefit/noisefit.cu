// Self-calibrated coil noise covariance on the device (coils/noisefit): the heavy per-pixel work of
// the fit, in float64 where the host is. One thread owns a pixel: ESPIRiT's C x C matrix M_q (the
// 2-D DFT of the calibration correlation R), its Hermitian eigendecomposition (cyclic complex
// Jacobi), the null projector P = I - V V^H and z = P y. The normal-equation sums are formed per
// pixel chunk and added in a fixed order afterwards, so the result does not depend on scheduling.
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ double2 cadd(double2 a, double2 b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// a * conj(b)
__device__ __forceinline__ double2 cmulc(double2 a, double2 b) {
    return make_double2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}
__device__ __forceinline__ double2 conjd(double2 a) { return make_double2(a.x, -a.y); }

// ifftshift on both axes and the column mask: img[b, y, x] = cols[sx] ? k[b, (y + h/2) % h, (x + w/2) % w] : 0.
extern "C" __global__ void nf_prep(const float2* k, float2* img, const unsigned char* cols, u32 bat,
                                   u32 h, u32 w) {
    u64 total = (u64)bat * h * w;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total; o += (u64)gridDim.x * blockDim.x) {
        u32 x = (u32)(o % w);
        u64 q = o / w;
        u32 y = (u32)(q % h);
        u64 b = q / h;
        u32 sy = (y + h / 2) % h, sx = (x + w / 2) % w;
        img[o] = cols[sx] ? k[(b * h + sy) * w + sx] : make_float2(0.f, 0.f);
    }
}

// The ACS window [h0, h0 + ah) x [w0, w0 + aw) of every (slice, coil) plane.
extern "C" __global__ void nf_acs(const float2* k, float2* acs, u32 bat, u32 h, u32 w, u32 h0,
                                  u32 w0, u32 ah, u32 aw) {
    u64 total = (u64)bat * ah * aw;
    for (u64 o = (u64)blockIdx.x * blockDim.x + threadIdx.x; o < total; o += (u64)gridDim.x * blockDim.x) {
        u32 x = (u32)(o % aw);
        u64 q = o / aw;
        u32 y = (u32)(q % ah);
        u64 b = q / ah;
        acs[o] = k[(b * h + h0 + y) * w + w0 + x];
    }
}

// Scratch of thread t: A (C x C, row-major) then V, element e at [e * nthr + t] so a warp's
// accesses are contiguous.
#define SA(e) scr[(u64)(e) * nthr + tid]
#define SV(e) scr[(u64)(cc + (e)) * nthr + tid]

// One slice: per pixel M_q, its eigendecomposition and P, z = P y into pz[pixel][P (C^2) | z (C)].
// img is the slice's (C, H, W) unshifted inverse transform; the centred pixel (qy, qx) reads
// ((qy + h - h/2) % h, (qx + w - w/2) % w) of it, times `scale` (the ortho normalisation).
extern "C" __global__ void nf_pixels(const float2* img, const double2* r, const double2* twy,
                                     const double2* twx, double2* scr, double2* pz, u32 c, u32 h,
                                     u32 w, u32 span, u32 nthr, double thresh, double scale) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    u32 cc = c * c, rec = cc + c;
    u64 npix = (u64)h * w;
    for (u64 pix = tid; pix < npix; pix += nthr) {
        u32 qy = (u32)(pix / w), qx = (u32)(pix % w);
        // M_q = sum_dy sum_dx twy[qy, dy] twx[qx, dx] R[dy, dx], lower triangle; the upper is its conjugate.
        for (u32 i = 0; i < c; ++i) {
            for (u32 j = 0; j <= i; ++j) {
                double2 acc = make_double2(0.0, 0.0);
                for (u32 dy = 0; dy < span; ++dy) {
                    double2 inner = make_double2(0.0, 0.0);
                    for (u32 dx = 0; dx < span; ++dx)
                        inner = cadd(inner, cmul(twx[qx * span + dx], r[((u64)dy * span + dx) * cc + i * c + j]));
                    acc = cadd(acc, cmul(twy[qy * span + dy], inner));
                }
                if (i == j) acc.y = 0.0;
                SA(i * c + j) = acc;
                SA(j * c + i) = conjd(acc);
                SV(i * c + j) = make_double2(i == j ? 1.0 : 0.0, 0.0);
                SV(j * c + i) = make_double2(i == j ? 1.0 : 0.0, 0.0);
            }
        }
        for (int sweep = 0; sweep < 60; ++sweep) {
            double off = 0.0, dia = 0.0;
            for (u32 p = 0; p < c; ++p) {
                dia += SA(p * c + p).x * SA(p * c + p).x;
                for (u32 q = p + 1; q < c; ++q) {
                    double2 a = SA(p * c + q);
                    off += a.x * a.x + a.y * a.y;
                }
            }
            if (!(off > 1e-32 * (dia + off))) break;
            for (u32 p = 0; p + 1 < c; ++p) {
                for (u32 q = p + 1; q < c; ++q) {
                    double2 apq = SA(p * c + q);
                    double rr = sqrt(apq.x * apq.x + apq.y * apq.y);
                    double app = SA(p * c + p).x, aqq = SA(q * c + q).x;
                    if (rr <= 1e-18 * (fabs(app) + fabs(aqq)) || rr == 0.0) continue;
                    double2 phc = make_double2(apq.x / rr, -apq.y / rr);  // e^{-i phi}
                    double tau = (aqq - app) / (2.0 * rr);
                    double t = copysign(1.0, tau) / (fabs(tau) + sqrt(1.0 + tau * tau));
                    double cs = rsqrt(1.0 + t * t), sn = t * cs;
                    // U = D G, D = diag(1, e^{-i phi}), G = [[cs, sn], [-sn, cs]]
                    double2 upp = make_double2(cs, 0.0), upq = make_double2(sn, 0.0);
                    double2 uqp = make_double2(-sn * phc.x, -sn * phc.y);
                    double2 uqq = make_double2(cs * phc.x, cs * phc.y);
                    for (u32 k = 0; k < c; ++k) {
                        double2 akp = SA(k * c + p), akq = SA(k * c + q);
                        SA(k * c + p) = cadd(cmul(akp, upp), cmul(akq, uqp));
                        SA(k * c + q) = cadd(cmul(akp, upq), cmul(akq, uqq));
                        double2 vkp = SV(k * c + p), vkq = SV(k * c + q);
                        SV(k * c + p) = cadd(cmul(vkp, upp), cmul(vkq, uqp));
                        SV(k * c + q) = cadd(cmul(vkp, upq), cmul(vkq, uqq));
                    }
                    for (u32 k = 0; k < c; ++k) {
                        double2 apk = SA(p * c + k), aqk = SA(q * c + k);
                        SA(p * c + k) = cadd(cmul(conjd(upp), apk), cmul(conjd(uqp), aqk));
                        SA(q * c + k) = cadd(cmul(conjd(upq), apk), cmul(conjd(uqq), aqk));
                    }
                    SA(p * c + q) = make_double2(0.0, 0.0);
                    SA(q * c + p) = make_double2(0.0, 0.0);
                    SA(p * c + p).y = 0.0;
                    SA(q * c + q).y = 0.0;
                }
            }
        }
        // P = I - sum over eigenvectors with lambda >= thresh of v v^H.
        double2* o = pz + pix * rec;
        for (u32 i = 0; i < c; ++i) {
            for (u32 j = 0; j < c; ++j) {
                double2 s = make_double2(0.0, 0.0);
                for (u32 e = 0; e < c; ++e)
                    if (SA(e * c + e).x >= thresh) s = cadd(s, cmulc(SV(i * c + e), SV(j * c + e)));
                o[i * c + j] = make_double2((i == j ? 1.0 : 0.0) - s.x, -s.y);
            }
        }
        u32 sy = (qy + h - h / 2) % h, sx = (qx + w - w / 2) % w;
        for (u32 i = 0; i < c; ++i) {
            double2 z = make_double2(0.0, 0.0);
            for (u32 j = 0; j < c; ++j) {
                float2 yj = img[((u64)j * h + sy) * w + sx];
                z = cadd(z, cmul(o[i * c + j], make_double2(yj.x * scale, yj.y * scale)));
            }
            o[cc + i] = z;
        }
    }
}

// One block per chunk of pixels: part[chunk][E] with E = C^4 + C^2, the normal entries
// sum_q P[i, j] conj(P[k, l]) at (i*C + k) * C^2 + j*C + l and the right-hand side z_i conj(z_k).
extern "C" __global__ void nf_partials(const double2* pz, double2* part, u32 c, u32 npix, u32 nch) {
    u32 cc = c * c, rec = cc + c, ent = cc * cc + cc;
    u32 p0 = (u32)((u64)blockIdx.x * npix / nch), p1 = (u32)((u64)(blockIdx.x + 1) * npix / nch);
    for (u32 e = threadIdx.x; e < ent; e += blockDim.x) {
        double2 acc = make_double2(0.0, 0.0);
        if (e < cc * cc) {
            u32 ik = e / cc, jl = e % cc;
            u32 i = ik / c, k = ik % c, j = jl / c, l = jl % c;
            for (u32 q = p0; q < p1; ++q) {
                const double2* p = pz + (u64)q * rec;
                acc = cadd(acc, cmulc(p[i * c + j], p[k * c + l]));
            }
        } else {
            u32 rr = e - cc * cc, i = rr / c, k = rr % c;
            for (u32 q = p0; q < p1; ++q) {
                const double2* z = pz + (u64)q * rec + cc;
                acc = cadd(acc, cmulc(z[i], z[k]));
            }
        }
        part[(u64)blockIdx.x * ent + e] = acc;
    }
}

// out[e] = sum over the partials in index order.
extern "C" __global__ void nf_reduce(const double2* part, double2* out, u32 nparts, u32 ent) {
    u32 e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ent) return;
    double2 acc = make_double2(0.0, 0.0);
    for (u32 p = 0; p < nparts; ++p) acc = cadd(acc, part[(u64)p * ent + e]);
    out[e] = acc;
}
