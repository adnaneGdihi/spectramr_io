//! Per-line pose plans: an op whose phase-encode lines see different renderings of the image
//! (`pulsatile_motion`, `respiratory_motion`, `local_intermittent_motion`,
//! `gradient_scaling_drift`) states which pose each
//! line comes from and how a pose is rendered ([`Render`]); the host ([`run`], through
//! [`pose_lines_by`]) and the device stage (`backend::cuda::degrade::kpose`) apply that plan. A
//! pose's grid is a float32 expression of the plan, evaluated in the same order on both, so the
//! warp is bitwise given the plan.

use super::super::core::error::Result;
use super::super::kernels::fft::Dir;
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_2d};
use super::super::kernels::math::axis::linspace_f32;
use super::kplan::C;
use super::kspace::{Mul, Per, centred_freqs, cis, fftc, ramp, scale};
use super::slab::{slab_grid, warp_slab};
use super::warp::{Space, pose_lines_by};
use super::{Applied, C32, Ctx};

/// How pose `p` of sample `s` is rendered from the sample's image.
pub(crate) enum Render {
    /// `pulsatile_motion`: the grid `(x + (amp[p] env) x, y + (amp[p] env) y)` over
    /// `linspace(-1, 1)`, bilinear, border padding, align_corners true.
    Pulse { env: Vec<f32>, amp: Vec<f32> },
    /// `respiratory_motion`: the slab displaced along AP (`ap_pe`: rows) by `(i - n / 2) f[p]`,
    /// zeros padding; `None` is the image itself.
    Scale { f: Vec<Option<f32>>, ap_pe: bool },
    /// `local_intermittent_motion`: pose 1 displaced by sample `s`'s bump with
    /// `region[s] = (centre_y, semi_y, centre_x, semi_x, sin φ, cos φ)` in `(peak, vy, vx)` units,
    /// border padding; pose 0 is the image itself.
    Region {
        region: Vec<[f32; 6]>,
        peak: f32,
        vy: f32,
        vx: f32,
    },
    /// `gradient_scaling_drift`: state `p` of sample `s` displaced by
    /// `(eps[p][s][0] cy[y], eps[p][s][1] cx[x])`, zeros padding.
    Drift {
        eps: Vec<Vec<[f32; 2]>>,
        cy: Vec<f32>,
        cx: Vec<f32>,
    },
}

/// `respiratory_motion`'s per-line shift `d[ky]` px: along phase-encode the factor
/// `exp(i C (0 + f_y d))` per line, else the readout ramp `exp(i C ((0 + f_y 0) + f_x d))`.
pub(crate) struct Shift {
    pub along_pe: bool,
    pub d: Vec<f32>,
}

/// One op's lines (`None`: every line from the image itself, no warp), renderer and shift.
/// `hybrid`: the op acts on whole lines only, so finite input stays in the hybrid `(ky, x)` space
/// ([`Space::hybrid_if_finite`]); non-finite input takes the full transform, the owner's spread.
pub(crate) struct Poses {
    pub lines: Option<Vec<usize>>,
    pub render: Render,
    pub shift: Option<Shift>,
    pub hybrid: bool,
}

/// `levels` as ranks into its distinct values, and those values ascending: a plan's tables hold
/// one entry per level the lines use (at most H), never one per possible level, whose count is a
/// user option (`n_states`, `n_phase_bins`) and can exceed memory.
pub(crate) fn distinct(levels: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut used = levels.to_vec();
    used.sort_unstable();
    used.dedup();
    let ranks = levels
        .iter()
        .map(|p| used.partition_point(|q| q < p))
        .collect();
    (ranks, used)
}

/// `((2 f - centre) / semi)²` for one axis of `n` (0 on a one-pixel axis).
pub(crate) fn region_term(n: usize, f: f32, centre: f32, semi: f32) -> f32 {
    if n == 1 {
        return 0.0;
    }
    let t = (f * 2.0 - centre) / semi;
    t * t
}

/// The displacement `(dy, dx)` in pixels of [`Render::Region`] at `(ty, tx)`.
fn region_disp(r: &[f32; 6], (peak, vy, vx): (f32, f32, f32), ty: f32, tx: f32) -> (f32, f32) {
    let rho2 = (0.0 + ty) + tx;
    let one = 1.0 - rho2;
    let bump = if one < 0.0 { 0.0 } else { one };
    let m = bump * bump * peak;
    (m * r[4] / vy, m * r[5] / vx)
}

/// Render pose `p` of sample `s` from `src` into `dst`; `false` for the image itself.
fn render(
    ctx: &Ctx,
    rd: &Render,
    (s, p): (usize, usize),
    src: &[C32],
    dst: &mut [C32],
) -> Result<bool> {
    let [_, c, h, w] = ctx.shape;
    match rd {
        Render::Pulse { env, amp } => {
            let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
            let a = amp[p];
            let mut g = Vec::with_capacity(2 * h * w);
            for (i, &y) in ys.iter().enumerate() {
                for (j, &x) in xs.iter().enumerate() {
                    let disp = a * env[i * w + j];
                    g.extend([x + disp * x, y + disp * y]);
                }
            }
            grid_sample_2d(
                src,
                [1, c, h, w],
                &g,
                [h, w],
                dst,
                Padding::Border,
                true,
                ctx.threads,
            )?;
        }
        Render::Scale { f, ap_pe } => {
            let Some(f) = f[p] else {
                return Ok(false);
            };
            let n = if *ap_pe { h } else { w };
            let g = slab_grid(h, w, |i| {
                let at = if *ap_pe { i / w } else { i % w };
                let d = (at as f32 - (n / 2) as f32) * f;
                if *ap_pe { (d, 0.0) } else { (0.0, d) }
            });
            warp_slab(&g, [c, h, w], src, dst, Padding::Zeros, ctx.threads)?;
        }
        Render::Region {
            region,
            peak,
            vy,
            vx,
        } => {
            if p == 0 {
                return Ok(false);
            }
            let r = &region[s];
            let (fy, fx) = (centred_freqs(h), centred_freqs(w));
            let ty: Vec<f32> = fy.iter().map(|&f| region_term(h, f, r[0], r[1])).collect();
            let tx: Vec<f32> = fx.iter().map(|&f| region_term(w, f, r[2], r[3])).collect();
            let g = slab_grid(h, w, |i| {
                region_disp(r, (*peak, *vy, *vx), ty[i / w], tx[i % w])
            });
            warp_slab(&g, [c, h, w], src, dst, Padding::Border, ctx.threads)?;
        }
        Render::Drift { eps, cy, cx } => {
            let [ey, ex] = eps[p][s];
            let g = slab_grid(h, w, |i| (ey * cy[i / w], ex * cx[i % w]));
            warp_slab(&g, [c, h, w], src, dst, Padding::Zeros, ctx.threads)?;
        }
    }
    Ok(true)
}

/// `plan` on `buf` on the host: the lines gathered from their poses, the shift, the inverse.
pub(crate) fn run(ctx: &Ctx, buf: &mut [C32], plan: Option<Poses>) -> Result<Applied> {
    let Some(Poses {
        lines,
        render: rd,
        shift,
        hybrid,
    }) = plan
    else {
        return Ok(Applied::Done);
    };
    let [_, _, h, w] = ctx.shape;
    let space = if hybrid {
        Space::hybrid_if_finite(buf)
    } else {
        Space::KSpace
    };
    let axes = space.axes();
    match &lines {
        Some(l) => {
            pose_lines_by(ctx, buf, l, space, |s, p, src, dst| {
                render(ctx, &rd, (s, p), src, dst)
            })?;
        }
        None => fftc(buf, h, w, axes, Dir::Forward, ctx.threads)?,
    }
    if let Some(Shift { along_pe, d }) = shift {
        let (ky, kx) = (centred_freqs(h), centred_freqs(w));
        if along_pe {
            let m: Vec<C32> = (0..h).map(|y| cis(C * (0.0 + ky[y] * d[y]))).collect();
            scale(buf, ctx.shape, Mul::Complex(&m), Per::Line, ctx.threads)?;
        } else {
            let t = ramp(
                h,
                w,
                |y, x| C * ((0.0 + ky[y] * 0.0) + kx[x] * d[y]),
                ctx.threads,
            )?;
            scale(buf, ctx.shape, Mul::Complex(&t), Per::Point, ctx.threads)?;
        }
    }
    fftc(buf, h, w, axes, Dir::Inverse, ctx.threads)?;
    Ok(Applied::Computed)
}

/// A pose-plan op's host kernel: its `*_plan`, run on `buf`.
macro_rules! host {
    ($( $f:ident($t:ty) = $plan:ident ),* $(,)?) => {$(
        fn $f(o: &$t, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
            super::poses::run(ctx, buf, $plan(o, ctx)?)
        }
    )*};
}
pub(crate) use host;
