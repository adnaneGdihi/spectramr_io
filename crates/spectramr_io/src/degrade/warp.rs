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
//!   `max_rotation` to `rotation_scale θ` (0.1 for the registry, the digital twin's own scale for
//!   its motion stage); no rotation takes the translation-only path, as the owner's.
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
//! The gather is in place: the k-space lines are written into `buf`, each sample's image read
//! from a copy. Peak memory: two complex planes sets (`2 C H W`: the sample's image and a rendered
//! pose), one grid (`2 H W`) and, for D6, one complex phase per `(sample, line, kx)`.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::Dir;
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_2d};
use super::super::kernels::math::axis::linspace_f32;
use super::draws::Kind;
use super::kspace::{Mul, Per, centred_freqs, fft2c, fftc, ramp, scale};
use super::op_read::endpoint_override;
use super::{Applied, C32, Ctx};

super::op::opts!(Complex RigidMotion = "rigid_motion" by rigid {
    max_translation: Option<f64> = opt_given(),
    max_translation_px: f64 = opt(10.0),
    max_rotation: Option<f64> = opt_given(),
});
super::op::numbers!(Complex Pulsatile = "pulsatile_motion" by pulsatile {
    max_amplitude_px = 9.0,
    base_freq_hz = 1.2,
    tr_s = 0.5,
    n_phase_bins = 16.0,
});

/// Where [`pose_lines_by`] leaves the gathered lines: centred k-space, or the hybrid `(ky, x)`
/// space before the readout FFT. A caller whose next step is `ifft2c` (or a per-line factor and
/// then `ifft2c`) takes `Hybrid` and inverts the phase-encode axis alone, since the readout pair
/// cancels around anything that acts on whole lines.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Space {
    KSpace,
    Hybrid,
}

impl Space {
    /// `Hybrid` for finite input. A non-finite value takes the full 2-D transform, as the owner
    /// does, since only that spreads it over the whole slice.
    pub(super) fn hybrid_if_finite(buf: &[C32]) -> Self {
        if buf.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            Space::Hybrid
        } else {
            Space::KSpace
        }
    }

    /// The centred-FFT axes that take this space back to the image.
    pub(super) fn axes(self) -> &'static [usize] {
        match self {
            Space::KSpace => &[1, 2],
            Space::Hybrid => &[1],
        }
    }
}

/// Centred k-space (or `space`) into `buf` where line `ky` of every sample comes from pose
/// `lines[ky]`, each pose rendered from the sample's image by `grid(s, p)` (`[H, W, 2]`).
fn pose_lines(
    ctx: &Ctx,
    buf: &mut [C32],
    lines: &[usize],
    space: Space,
    grid: impl Fn(usize, usize) -> Vec<f32>,
    padding: Padding,
    align_corners: bool,
) -> Result<()> {
    let [_, c, h, w] = ctx.shape;
    pose_lines_by(ctx, buf, lines, space, |s, p, src, dst| {
        let g = grid(s, p);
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
        Ok(true)
    })
}

/// [`pose_lines`] with any renderer: `render(s, p, image, pose)` writes pose `p` of sample `s`
/// from its image, or returns `false` for a pose that is the image itself. `buf` holds the images
/// on entry and the gathered k-space on return (`lines` has one pose per phase-encode line, so
/// every line is written); each sample's image is read from a copy, since its lines overwrite it.
/// With finite input each pose gets only the phase-encode FFT, and the readout FFT runs once on the
/// gathered lines (`Space::KSpace`) or not at all (`Space::Hybrid`), since a pose contributes whole
/// lines. Non-finite input takes the full transform per pose, which is the owner's NaN spread, and
/// asks for `Space::KSpace`.
pub(crate) fn pose_lines_by(
    ctx: &Ctx,
    buf: &mut [C32],
    lines: &[usize],
    space: Space,
    render: impl Fn(usize, usize, &[C32], &mut [C32]) -> Result<bool>,
) -> Result<()> {
    let [b, c, h, w] = ctx.shape;
    let hybrid = Space::hybrid_if_finite(buf) == Space::Hybrid;
    if lines.len() != h {
        return Err(Error::Value(format!(
            "{} pose lines for {h} phase-encode lines",
            lines.len()
        )));
    }
    let n = c * h * w;
    let mut used = lines.to_vec();
    used.sort_unstable();
    used.dedup();
    let (mut x, mut z) = (vec![C32::new(0.0, 0.0); n], vec![C32::new(0.0, 0.0); n]);
    for (s, k) in buf.chunks_exact_mut(n).take(b).enumerate() {
        x.copy_from_slice(k);
        for &p in &used {
            if !render(s, p, &x, &mut z)? {
                z.copy_from_slice(&x);
            }
            if hybrid {
                fftc(&mut z, h, w, &[1], Dir::Forward, ctx.threads)?;
            } else {
                fft2c(&mut z, (h, w, 1), Dir::Forward, ctx.threads)?;
            }
            for coil in 0..c {
                for (ky, _) in lines.iter().enumerate().filter(|&(_, &q)| q == p) {
                    let at = (coil * h + ky) * w;
                    k[at..at + w].copy_from_slice(&z[at..at + w]);
                }
            }
        }
    }
    if hybrid && space == Space::KSpace {
        fftc(buf, h, w, &[2], Dir::Forward, ctx.threads)?;
    }
    Ok(())
}

/// `affine_grid` of the rotation `[[c, -s, 0], [s, c, 0]]` over `(h, w)` with
/// `align_corners=False` (base `linspace(-1, 1, n) (n - 1) / n`): `[h, w, 2]` `(x, y)` in float32.
/// torch sums its `bmm`'s three products in its own order, so a point may differ by a grid ulp.
pub fn rotation_grid(h: usize, w: usize, c: f32, s: f32) -> Vec<f32> {
    let (bx, by) = (affine_base(w), affine_base(h));
    let mut g = Vec::with_capacity(2 * h * w);
    for &y in &by {
        for &x in &bx {
            g.extend([x * c + y * -s, x * s + y * c]);
        }
    }
    g
}

/// `affine_grid`'s base axis with `align_corners=False`: `linspace(-1, 1, n) (n - 1) / n`.
pub(crate) fn affine_base(n: usize) -> Vec<f32> {
    let (m, q) = ((n - 1) as f32, n as f32);
    linspace_f32(-1.0, 1.0, n)
        .iter()
        .map(|&v| v * m / q)
        .collect()
}

fn rigid(o: &RigidMotion, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    rigid_scaled(o, ctx, buf, 0.1)
}

/// D6's draws and severities: `d = 2 u - 1` (`per = 2 H + P` per sample: `dx`, `dy` per line,
/// one angle per pose), the translation and rotation scales, and the pose of each line.
pub(crate) struct RigidPlan {
    pub d: Vec<f32>,
    pub per: usize,
    pub mt: f32,
    pub mr: f32,
    /// `max_rotation > 0` (NaN included), decided in float64 as the owner does.
    pub rotate: bool,
    pub lines: Vec<usize>,
}

/// D6's plan with `max_rotation` defaulting to `rotation_scale θ`; `None` when there is neither
/// translation nor rotation (the draws are taken either way).
pub(crate) fn rigid_plan(
    o: &RigidMotion,
    ctx: &Ctx,
    rotation_scale: f64,
) -> Result<Option<RigidPlan>> {
    let over = ("max_translation", o.max_translation);
    let endpoint = ("max_translation_px", o.max_translation_px);
    let (given, px) = endpoint_override("rigid_motion", over, endpoint, 10.0)?;
    let mt = given.unwrap_or(ctx.theta * px) as f32;
    let mr = o.max_rotation.unwrap_or(ctx.theta * rotation_scale);
    let [b, _, h, _] = ctx.shape;
    let np = h.min(8);
    let per = 2 * h + np;
    let u = ctx.draw("rand", Kind::Uniform, b, per)?;
    if mt == 0.0 && mr <= 0.0 {
        return Ok(None);
    }
    let mut d = Vec::with_capacity(b * per);
    for s in 0..b {
        d.extend(u.sample(s)?.iter().map(|&v| v * 2.0 - 1.0));
    }
    let to_pose = linspace_f32(0.0, (np as f64 - 1e-6) as f32, h);
    let lines = to_pose.iter().map(|&v| v as usize).collect();
    let rotate = mr > 0.0 || mr.is_nan();
    let mr = mr as f32;
    Ok(Some(RigidPlan {
        d,
        per,
        mt,
        mr,
        rotate,
        lines,
    }))
}

/// D6 with `max_rotation` defaulting to `rotation_scale θ`.
pub(crate) fn rigid_scaled(
    o: &RigidMotion,
    ctx: &Ctx,
    buf: &mut [C32],
    rotation_scale: f64,
) -> Result<Applied> {
    let Some(RigidPlan {
        d,
        per,
        mt,
        mr,
        rotate,
        lines,
    }) = rigid_plan(o, ctx, rotation_scale)?
    else {
        return Ok(Applied::Done);
    };
    let [b, _, h, w] = ctx.shape;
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
    if !rotate {
        fft2c(buf, (h, w, 1), Dir::Forward, ctx.threads)?;
    } else {
        pose_lines(
            ctx,
            buf,
            &lines,
            Space::KSpace,
            |s, p| {
                let a = d[s * per + 2 * h + p] * mr;
                rotation_grid(h, w, a.cos(), a.sin())
            },
            Padding::Zeros,
            false,
        )?;
    }
    scale(
        buf,
        ctx.shape,
        Mul::Complex(&phase),
        Per::Point,
        ctx.threads,
    )?;
    fft2c(buf, (h, w, 1), Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}

fn pulsatile(o: &Pulsatile, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let amp_px = o.max_amplitude_px;
    let (f, tr) = (o.base_freq_hz, o.tr_s);
    let bins = o.n_phase_bins;
    if bins.fract() != 0.0 || bins < 1.0 {
        return Err(Error::Value(format!(
            "n_phase_bins must be an integer >= 1; got {bins:?}"
        )));
    }
    let nb = bins as usize;
    let u = ctx.draw("rand", Kind::Uniform, 1, 1)?;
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
    let space = Space::hybrid_if_finite(buf);
    pose_lines(
        ctx,
        buf,
        &lines,
        space,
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
    fftc(buf, h, w, space.axes(), Dir::Inverse, ctx.threads)?;
    Ok(Applied::Done)
}
