//! Non-translational motion on 2-D slices (family iii): the image is re-rendered in a few poses
//! with [`grid_sample`] (torch's rule, `kernels/interp/grid_sample.rs`), each pose taken to
//! centred k-space, and every phase-encode line copied from the pose it was acquired in
//! ([`pose_lines`], the one owner of that gather).
//!
//! - D6 `rigid_motion` (`slice2d/motion.py::_delegate_rigid_motion` ->
//!   `digital_twin/motion.py::simulate_rigid_motion_kspace`): `P = min(8, H)` rotation poses,
//!   angle `(2 u - 1) max_rotation`, rendered by `affine_grid` (align_corners false) and
//!   `grid_sample` (zeros padding, align_corners false); line `ky` takes pose
//!   `trunc(linspace(0, P - 1e-6, H)[ky])`; then every line gains its own translation
//!   `exp(-2πi (kx dx + ky dy))`, `dx, dy = (2 u - 1) max_translation`. Draw `rand`, `2 H + P`
//!   uniforms per sample (`dx`, `dy`, angles; the owner's `per_sample_rand`). `max_translation`
//!   defaults to `θ max_translation_px` (raises if both are given with a changed endpoint) and
//!   `max_rotation` to `0.1 θ`; no rotation takes the translation-only path, as the owner's.
//! - D7 `pulsatile_motion` (`slice2d/motion.py::degrade_pulsatile_motion`): `n_phase_bins`
//!   poses of the radial deformation `p + a sin(c_b) env(p) p` (`env = exp(-|p|^2 / 0.5) /
//!   (0.5 e^-0.5)`, `a = f32(θ max_amplitude_px 2 / max(max(H, W) - 1, 1))`, `c_b` the bin
//!   centres), `grid_sample` border, align_corners true; line `ky` takes the bin of
//!   `(2π f TR ky + φ0) mod 2π`, `φ0 = 2π u`. Draw `rand`, one uniform per call. Only the bins a
//!   line uses are rendered.
//!
//! θ <= 0 (no translation and no rotation for D6) returns the complexified `x` where the owners
//! round through the FFT pair. Natively the draws are the call's stream and do not depend on θ, so
//! a pose's angle and a line's shift are linear in θ. Equivalence given the owner's draws: the
//! sampling is bitwise given the grid, the grids differ from torch's by `sin`/`cos`/`exp` (libm
//! against SLEEF) and, for D6, `affine_grid`'s float32 matrix product; the FFT pair `FFT_RTOL`.
//! Peak memory: per sample two float32 planes sets for the parts and two for a rendered pose, one
//! complex pose (`C H W`), the k-space result (`B C H W`) and, for D6, one complex phase per
//! `(sample, line, kx)`.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_2d};
use super::super::masks::traj::linspace_f32;
use super::draws::{Kind, Src};
use super::kspace::{Mul, Per, centred_freqs, fft2c, ramp, scale};
use super::{Applied, C32, Ctx};

/// Centred k-space of `buf` where line `ky` of sample `s` comes from pose `pose(s)[ky]`, each
/// pose rendered from the sample's image by `grid(s, p)` (`[H, W, 2]`).
fn pose_lines(
    ctx: &Ctx,
    buf: &[C32],
    pose: impl Fn(usize) -> Vec<usize>,
    grid: impl Fn(usize, usize) -> Vec<f32>,
    padding: Padding,
    align_corners: bool,
) -> Result<Vec<C32>> {
    let [_, c, h, w] = ctx.shape;
    pose_lines_by(ctx, buf, pose, |s, p, src, dst| {
        let g = grid(s, p);
        for (src, dst) in src.into_iter().zip(dst) {
            grid_sample_2d(
                src,
                [1, c, h, w],
                &g,
                [h, w],
                dst,
                padding,
                align_corners,
                ctx.threads,
            )?;
        }
        Ok(true)
    })
}

/// The `(re, im)` planes a render reads, and the two it writes.
pub(super) type Parts<'a> = [&'a [f32]; 2];
pub(super) type PartsMut<'a> = [&'a mut [f32]; 2];

/// [`pose_lines`] with any renderer: `render(s, p, src, dst)` writes pose `p` of sample `s` from
/// its `(re, im)` parts, or returns `false` for a pose that is the image itself.
pub(super) fn pose_lines_by(
    ctx: &Ctx,
    buf: &[C32],
    pose: impl Fn(usize) -> Vec<usize>,
    render: impl Fn(usize, usize, Parts, PartsMut) -> Result<bool>,
) -> Result<Vec<C32>> {
    let [b, c, h, w] = ctx.shape;
    let n = c * h * w;
    let mut out = vec![C32::new(0.0, 0.0); b * n];
    let (mut re, mut im) = (vec![0f32; n], vec![0f32; n]);
    let (mut rr, mut ri) = (vec![0f32; n], vec![0f32; n]);
    let mut z = vec![C32::new(0.0, 0.0); n];
    for s in 0..b {
        let x = &buf[s * n..][..n];
        for (k, v) in x.iter().enumerate() {
            (re[k], im[k]) = (v.re, v.im);
        }
        let lines = pose(s);
        let mut used: Vec<usize> = lines.clone();
        used.sort_unstable();
        used.dedup();
        for p in used {
            if render(s, p, [&re, &im], [&mut rr, &mut ri])? {
                for (k, v) in z.iter_mut().enumerate() {
                    *v = C32::new(rr[k], ri[k]);
                }
            } else {
                z.copy_from_slice(x);
            }
            fft2c(&mut z, (h, w, 1), Dir::Forward, ctx.threads)?;
            for coil in 0..c {
                for (ky, _) in lines.iter().enumerate().filter(|&(_, &q)| q == p) {
                    let at = (coil * h + ky) * w;
                    out[s * n + at..][..w].copy_from_slice(&z[at..at + w]);
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn rigid(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let (given, px) = ctx.endpoint_override(
        "rigid_motion",
        "max_translation",
        "max_translation_px",
        10.0,
    )?;
    let mt = given.unwrap_or(ctx.theta * px) as f32;
    let mr = ctx.opt("max_rotation", ctx.theta * 0.1)?;
    let [b, _, h, w] = ctx.shape;
    let np = h.min(8);
    let per = 2 * h + np;
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, b, per, per, 0)?;
    if mt == 0.0 && mr <= 0.0 {
        return Ok(Applied::Done);
    }
    let mut d = Vec::with_capacity(b * per);
    for s in 0..b {
        d.extend(u.sample(s)?.iter().map(|&v| v * 2.0 - 1.0));
    }
    let (kx, ky) = (centred_freqs(w), centred_freqs(h));
    let cst = (-std::f64::consts::TAU) as f32;
    let phase = ramp(
        b * h,
        w,
        |l, x| {
            let (s, y) = (l / h, l % h);
            let (dx, dy) = (d[s * per + y] * mt, d[s * per + h + y] * mt);
            cst * (kx[x] * dx + ky[y] * dy)
        },
        ctx.threads,
    )?;
    let mut k = if mr <= 0.0 {
        let mut k = buf.to_vec();
        fft2c(&mut k, (h, w, 1), Dir::Forward, ctx.threads)?;
        k
    } else {
        let mr = mr as f32;
        let to_pose = linspace_f32(0.0, (np as f64 - 1e-6) as f32, h);
        let lines: Vec<usize> = to_pose.iter().map(|&v| v as usize).collect();
        // affine_grid, align_corners false: base `linspace(-1, 1, n) (n - 1) / n`.
        let base = |n: usize| -> Vec<f32> {
            let (m, q) = ((n - 1) as f32, n as f32);
            linspace_f32(-1.0, 1.0, n)
                .iter()
                .map(|&v| v * m / q)
                .collect()
        };
        let (bx, by) = (base(w), base(h));
        pose_lines(
            ctx,
            buf,
            |_| lines.clone(),
            |s, p| {
                let a = d[s * per + 2 * h + p] * mr;
                let (cs, sn) = (a.cos(), a.sin());
                let mut g = Vec::with_capacity(2 * h * w);
                for &y in &by {
                    for &x in &bx {
                        g.extend([x * cs + y * -sn, x * sn + y * cs]);
                    }
                }
                g
            },
            Padding::Zeros,
            false,
        )?
    };
    scale(
        &mut k,
        ctx.shape,
        Mul::Complex(&phase),
        Per::Point,
        ctx.threads,
    )?;
    fft2c(&mut k, (h, w, 1), Dir::Inverse, ctx.threads)?;
    buf.copy_from_slice(&k);
    Ok(Applied::Done)
}

pub(super) fn pulsatile(ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let amp_px = ctx.opt("max_amplitude_px", 9.0)?;
    let (f, tr) = (ctx.opt("base_freq_hz", 1.2)?, ctx.opt("tr_s", 0.5)?);
    let bins = ctx.opt("n_phase_bins", 16.0)?;
    if bins.fract() != 0.0 || bins < 1.0 {
        return Err(Error::Value(format!(
            "n_phase_bins must be an integer >= 1; got {bins:?}"
        )));
    }
    let nb = bins as usize;
    let u = Src::new(ctx.draws, ctx.stream, "rand", Kind::Uniform, 1, 1, 1, 0)?;
    if ctx.theta <= 0.0 {
        return Ok(Applied::Done);
    }
    let [_, _, h, w] = ctx.shape;
    let two_pi = std::f64::consts::TAU as f32;
    let phi0 = u.sample(0)?[0] * two_pi;
    let step = (std::f64::consts::TAU * f * tr) as f32;
    let lines: Vec<usize> = (0..h)
        .map(|ky| {
            let lp = (step * ky as f32 + phi0) % two_pi;
            ((lp / two_pi * nb as f32) as usize).min(nb - 1)
        })
        .collect();
    let width = (std::f64::consts::TAU / nb as f64) as f32;
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let norm = (0.5 * (-0.5f64).exp()) as f32;
    let env: Vec<f32> = ys
        .iter()
        .flat_map(|&y| {
            xs.iter()
                .map(move |&x| (-((x * x + y * y) / 0.5)).exp() / norm)
        })
        .collect();
    let amp = (ctx.theta * amp_px * 2.0 / (h.max(w).saturating_sub(1).max(1)) as f64) as f32;
    let k = pose_lines(
        ctx,
        buf,
        |_| lines.clone(),
        |_, p| {
            let a = amp * ((p as f32 + 0.5) * width).sin();
            let mut g = Vec::with_capacity(2 * h * w);
            for (i, &y) in ys.iter().enumerate() {
                for (j, &x) in xs.iter().enumerate() {
                    let disp = a * env[i * w + j];
                    g.extend([x + disp * x, y + disp * y]);
                }
            }
            g
        },
        Padding::Border,
        true,
    )?;
    buf.copy_from_slice(&k);
    fft2c(buf, (h, w, 1), Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
