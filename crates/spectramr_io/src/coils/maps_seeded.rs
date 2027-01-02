//! Seeded smooth coil maps of one sample (`degradations/catalogue/sense_core.py::
//! seeded_smooth_csm`; a slice is the plane `z = 0`): coil `c` is a Gaussian lobe of width
//! `0.6 + 0.3 u_3` centred on a jittered Fibonacci-sphere point of radius 1.2, times the phase
//! `exp(i (pi t_c . r + phi_c))`, the maps scaled to unit sum of squares per pixel. The eight
//! uniforms of coil `c` are `u[8 c..8 c + 8]` (the owner's `per_sample_rand(B, C, 8)`), `zs`,
//! `ys` and `xs` the coordinate axes. Every step runs in the owner's float32 order; `exp`, `sin` and `cos`
//! are libm against SLEEF, an ulp or two. Peak memory: the maps plus one float32 `rss` plane.

use super::super::core::error::Result;
use super::super::core::scoped_par;
use super::super::kernels::math::Real;
use super::super::kernels::math::powpos::exp_f32;
use super::super::kernels::math::sincos::sincos_f32;
use num_complex::Complex;

type C32 = Complex<f32>;

pub(crate) struct Lobe {
    pub centre: [f32; 3],
    pub width: f32,
    pub tilt: [f32; 3],
    pub phi0: f32,
}

/// Coil `i` of `coils` from its eight uniforms `u`.
pub(crate) fn lobe(i: usize, coils: usize, u: &[f32]) -> Lobe {
    let (f, golden) = (
        i as f32 + 0.5,
        (std::f64::consts::PI * (3.0 - 5f64.sqrt())) as f32,
    );
    let pz = 1.0 - 2.0 * f / coils as f32;
    let ring = (1.0 - pz * pz).sqrt();
    let ang = f * golden;
    let base = [pz, ring * ang.sin(), ring * ang.cos()];
    let jit = |k: usize| 0.15f32 * (2.0 * u[k] - 1.0);
    Lobe {
        centre: [0, 1, 2].map(|k| 1.2f32 * (base[k] + jit(k))),
        width: 0.3f32 * u[3] + 0.6f32,
        tilt: [4, 5, 6].map(|k| 2.0 * u[k] - 1.0),
        phi0: std::f64::consts::TAU as f32 * u[7],
    }
}

fn plane(l: &Lobe, z: f32, ys: &[f32], xs: &[f32], out: &mut [C32]) {
    let (pi, w2) = (std::f64::consts::PI as f32, 2.0 * (l.width * l.width));
    let dz = z - l.centre[0];
    let rz = dz * dz;
    for (y, row) in ys.iter().zip(out.chunks_mut(xs.len())) {
        let dy = y - l.centre[1];
        for (x, v) in xs.iter().zip(row) {
            let dx = x - l.centre[2];
            let r2 = (rz + dy * dy) + dx * dx;
            let amp = exp_f32(-r2 / w2);
            let s = (l.tilt[0] * z + l.tilt[1] * y) + l.tilt[2] * x;
            let phase = pi * s + l.phi0;
            let (sn, cs) = sincos_f32(phase);
            *v = C32::new(amp * cs, amp * sn);
        }
    }
}

/// The `(C, H, W)` maps of `u.len() / 8` coils.
pub fn seeded_smooth_csm(u: &[f32], ys: &[f32], xs: &[f32], threads: usize) -> Result<Vec<C32>> {
    seeded_smooth_csm_3d(u, [&[0.0], ys, xs], threads)
}

/// The `(C, D, H, W)` maps of `u.len() / 8` coils on the axes `[zs, ys, xs]`.
pub(crate) fn seeded_smooth_csm_3d(
    u: &[f32],
    [zs, ys, xs]: [&[f32]; 3],
    threads: usize,
) -> Result<Vec<C32>> {
    let slice = ys.len() * xs.len();
    let (coils, hw) = (u.len() / 8, zs.len() * slice);
    let mut maps = vec![C32::new(0.0, 0.0); coils * hw];
    let threads = scoped_par::threads_for(maps.len() * 16, threads);
    let d = zs.len();
    scoped_par::try_for_each_run(&mut maps, slice, threads, |first, run| -> Result<()> {
        for (k, p) in run.chunks_mut(slice).enumerate() {
            let (c, z) = ((first + k) / d, (first + k) % d);
            plane(&lobe(c, coils, &u[c * 8..][..8]), zs[z], ys, xs, p);
        }
        Ok(())
    })?;
    let mut rss = vec![0f32; hw];
    scoped_par::try_for_each_run(&mut rss, xs.len(), threads, |first, run| -> Result<()> {
        let at = first * xs.len();
        for (c, p) in maps.chunks(hw).enumerate() {
            for (r, v) in run.iter_mut().zip(&p[at..]) {
                let a = <f32 as Real>::hypot(v.re, v.im);
                *r = if c == 0 { a * a } else { *r + a * a };
            }
        }
        for r in run {
            let s = r.sqrt();
            *r = if s < f32::MIN_POSITIVE {
                f32::MIN_POSITIVE
            } else {
                s
            };
        }
        Ok(())
    })?;
    scoped_par::try_for_each_run(&mut maps, slice, threads, |first, run| -> Result<()> {
        for (k, p) in run.chunks_mut(slice).enumerate() {
            for (v, r) in p.iter_mut().zip(&rss[(first + k) % d * slice..]) {
                *v = C32::new(v.re / r, v.im / r);
            }
        }
        Ok(())
    })?;
    Ok(maps)
}
