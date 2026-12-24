//! `bssfp_planet`: T1, T2, M0 and off-resonance of phase-cycled balanced SSFP by an ellipse fit.
//!
//! Over the phase increment the signal runs along an ellipse whose minor axis points to the
//! origin (Shcherbakova). The direct least-squares fit (Fitzgibbon) is made on samples centred and
//! whitened, where the linear terms drop out; its generalised eigenproblem has one positive root.

use super::bssfp::{self, BSSFP};
use super::cpu_bssfp::{Found, Samples};
use crate::core::error::{Error, Result};
use crate::solvers::Backend;
use crate::solvers::check::Shape;
use crate::solvers::meta::{PhaseNeed, SolverMeta};
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

const NAME: &str = "bssfp_planet";
/// An ellipse has 5 numbers, and one more point shows whether it fits.
const LEAST: usize = 6;
pub(super) const NEWTON: usize = 60;

pub static META: SolverMeta = SolverMeta {
    name: NAME,
    needs_phase: PhaseNeed::Complex,
    doc: "T1, T2, M0 and off-resonance of phase-cycled balanced SSFP images, coil-combined and \
          complex, at 6 or more different RF phase increments: an ellipse fit, whose centre and \
          semi-axes give E1 and E2, then the phase of each sample on it. Needs a flip angle above \
          the Ernst angle and one tissue per voxel. A second pool passes as valid with a wrong T1: \
          5 % of fat 220 Hz away raises a T1 of 830 ms by 17 to 21 % and 10 % by 23 to 27 %, and \
          at 20 % up to a third of the voxels are still valid. b0 is known up to 1 / TR.",
    citation: "Shcherbakova et al., Magn Reson Med 79:711 (2018)",
    refuse,
    ..BSSFP
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    bssfp::check(NAME, LEAST, s, p)
}

fn cycles(degrees: &[f64]) -> Result<()> {
    let mut turns: Vec<f64> = degrees.iter().map(|d| d.rem_euclid(360.0)).collect();
    turns.sort_by(f64::total_cmp);
    let around = |k: usize| turns.get(k + 1).map_or(turns[0] + 360.0, |t| *t) - turns[k];
    let different = (0..turns.len()).filter(|&k| around(k) > 1e-2).count();
    if different < LEAST {
        return Err(Error::Value(format!(
            "{NAME}: needs {LEAST} different phase increments; phase_cycle has {different}"
        )));
    }
    Ok(())
}

pub fn run<S: Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    bssfp::run(s, i, p, (NAME, cycles), out, rec)
}

/// The conic `v0 p^2 + v1 p q + v2 q^2` of `M v = l C v`, `l > 0`, `v^T C v = 4 v0 v2 - v1^2`, for
/// the symmetric `M = [m0 m1 m2; m1 m3 m4; m2 m4 m5] >= 0`.
#[inline(always)]
fn conic(m: [f64; 6]) -> [f64; 3] {
    // det(M - l C) = 0 as l^3 + p l^2 + q l - r, monotone and convex above its positive root.
    let p = m[3] - m[2];
    let q = -(m[0] * m[5] - 4.0 * m[1] * m[4] - m[2] * m[2] + 4.0 * m[2] * m[3]) / 4.0;
    let det = m[0] * (m[3] * m[5] - m[4] * m[4]) - m[1] * (m[1] * m[5] - m[2] * m[4])
        + m[2] * (m[1] * m[4] - m[2] * m[3]);
    let r = det.max(0.0) / 4.0;
    let mut l = (m[0] + 2.0 * m[2] + m[5]) / 4.0;
    for _ in 0..NEWTON {
        let step = (((l + p) * l + q) * l - r) / ((3.0 * l + 2.0 * p) * l + q);
        let next = (l - step).max(0.0);
        // A NaN stops too.
        if next.partial_cmp(&l) != Some(std::cmp::Ordering::Less) {
            break;
        }
        l = next;
    }
    let rows = [
        [m[0], m[1], m[2] - 2.0 * l],
        [m[1], m[3] + l, m[4]],
        [m[2] - 2.0 * l, m[4], m[5]],
    ];
    // The null vector is the longest cross product of two rows.
    let (mut best, mut most) = ([0.0; 3], -1.0);
    for (j, k) in [(0, 1), (0, 2), (1, 2)] {
        let (u, w) = (rows[j], rows[k]);
        let x = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        let size = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        if size > most {
            (best, most) = (x, size);
        }
    }
    best
}

/// `E2`, `b` and the phase from the ellipse of the samples.
#[inline(always)]
pub(super) fn find(s: &Samples) -> Found {
    let n = s.re.len();
    let w = 1.0 / n as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for k in 0..n {
        mx += s.re[k];
        my += s.im[k];
    }
    let (mx, my) = (mx * w, my * w);
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for k in 0..n {
        let (x, y) = (s.re[k] - mx, s.im[k] - my);
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    // Whitened by the Cholesky factor [l0 0; l1 l2] of the covariance.
    let l0 = (xx * w).sqrt();
    let l1 = xy * w / l0;
    let l2 = (yy * w - l1 * l1).sqrt();
    // Moments of (p^2, p q, q^2) among themselves and with (p, q); with 1 they are (1, 0, 1).
    let (mut f, mut g) = ([0.0; 5], [0.0; 4]);
    for k in 0..n {
        let p = (s.re[k] - mx) / l0;
        let q = (s.im[k] - my - l1 * p) / l2;
        let (pp, pq, qq) = (p * p, p * q, q * q);
        f[0] += pp * pp;
        f[1] += pp * pq;
        f[2] += pp * qq;
        f[3] += pq * qq;
        f[4] += qq * qq;
        g[0] += pp * p;
        g[1] += pp * q;
        g[2] += pq * q;
        g[3] += qq * q;
    }
    let (f, g) = (f.map(|v| v * w), g.map(|v| v * w));
    let v = conic([
        f[0] - g[0] * g[0] - g[1] * g[1] - 1.0,
        f[1] - g[0] * g[1] - g[1] * g[2],
        f[2] - g[0] * g[2] - g[1] * g[3] - 1.0,
        f[2] - g[1] * g[1] - g[2] * g[2],
        f[3] - g[1] * g[2] - g[2] * g[3],
        f[4] - g[2] * g[2] - g[3] * g[3] - 1.0,
    ]);
    // The linear and constant terms, the centre and the shape matrix of the whitened ellipse.
    let e = -(g[0] * v[0] + g[1] * v[1] + g[2] * v[2]);
    let h = -(g[1] * v[0] + g[2] * v[1] + g[3] * v[2]);
    let det = 4.0 * v[0] * v[2] - v[1] * v[1];
    let (p, q) = (
        (v[1] * h - 2.0 * v[2] * e) / det,
        (v[1] * e - 2.0 * v[0] * h) / det,
    );
    let size = 4.0 * (v[0] + v[2] - 0.5 * (e * p + h * q)) / det;
    let (sp, sc, sq) = (size * v[2], -0.5 * size * v[1], size * v[0]);
    let (cx, cy) = (mx + l0 * p, my + l1 * p + l2 * q);
    let sxx = l0 * l0 * sp;
    let sxy = l0 * (l1 * sp + l2 * sc);
    let syy = l1 * l1 * sp + 2.0 * l1 * l2 * sc + l2 * l2 * sq;
    // Semi-axes squared, and the direction of the minor one towards the centre.
    let gap = (0.25 * (sxx - syy) * (sxx - syy) + sxy * sxy).sqrt();
    let major = 0.5 * (sxx + syy) + gap;
    let minor = (sxx * syy - sxy * sxy) / major;
    let (sin, cos) = (0.5 * (-2.0 * sxy).atan2(syy - sxx)).sin_cos();
    let along = cx * cos + cy * sin;
    let to = if along < 0.0 { -1.0 } else { 1.0 };
    let (ux, uy, x) = (to * cos, to * sin, along * to);
    // The geometry of the model: centre x, semi-axes sqrt(minor) along it and sqrt(major) across.
    let (x2, near) = (x * x, minor.sqrt());
    let b = ((x2 * minor - (x2 + major) * (minor - major)).sqrt() - x * near) / (x2 + major);
    let far = major.sqrt();
    let a = far / (x * (1.0 - b * b).sqrt() + b * far);
    let m = x * (1.0 - b * b) / (1.0 - a * b);
    // cos y of every sample, and its two coefficients on cos p, sin p.
    let (mut kc, mut ks) = (0.0, 0.0);
    for k in 0..n {
        let z = s.re[k] * ux + s.im[k] * uy;
        let turn = (m - z) / (a * m - b * z);
        kc += turn * s.cos[k];
        ks += turn * s.sin[k];
    }
    let c = s.inverse[0] * kc + s.inverse[1] * ks;
    let d = s.inverse[1] * kc + s.inverse[2] * ks;
    let size = (c * c + d * d).sqrt();
    (a, b, [c / size, d / size])
}
