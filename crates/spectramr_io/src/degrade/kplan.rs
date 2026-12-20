//! A multiplier op apart from the device that runs it ([`KPlan`]): an op's `*_plan` function is
//! the one owner of what it computes (its checks, draws and factors), and the host ([`run`]) and
//! the CUDA stage (`cuda::kplan`) each apply the plan. Factors the device can rebuild from a few
//! numbers (the motion ramps) stay compact here ([`Phase`]); the host expands them with the same
//! float32 expression the op always used, so the host result does not move.

use super::super::core::error::Result;
use super::super::masks::bernoulli;
use super::draws::Src;
use super::kspace::{
    Mul, Per, centred_freqs, ramp, scale, through_kspace, through_kspace_unless_one,
};
use super::{Applied, C32, Ctx};

/// One factor per [`Per`], shared by every sample (`n`) or per sample (`B n`, sample-major).
pub(crate) enum Factors {
    Real(Vec<f32>),
    Complex(Vec<C32>),
}

impl Factors {
    fn as_mul(&self) -> Mul<'_> {
        match self {
            Factors::Real(m) => Mul::Real(m),
            Factors::Complex(m) => Mul::Complex(m),
        }
    }

    /// Every factor is exactly one (`(1, ±0)` for a complex one).
    #[cfg(feature = "cuda")]
    pub(crate) fn all_one(&self) -> bool {
        match self {
            Factors::Real(m) => m.iter().all(|&v| v == 1.0),
            Factors::Complex(m) => m.iter().all(|v| v.re == 1.0 && v.im == 0.0),
        }
    }
}

/// Where the factors multiply: through k-space (`fft2c`, multiply, `ifft2c`), always or unless
/// every factor is one (then `x` is returned as it is), or on the image itself.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Domain {
    Always,
    UnlessOne,
    // Constructed by the image-domain phase ops (lane L9a's concomitant_phase).
    #[allow(dead_code)]
    Image,
}

/// A readout phase ramp `exp(i phi(line, kx))` through k-space, one value per line (`H`, or `B H`
/// sample-major), `c = f32(-2 pi)`.
pub(crate) enum Phase {
    /// `phi = c kx d[line]` (the readout line shift of the motion ops and `b0_drift`).
    Shift(Vec<f32>),
    /// `phi = c (f_pe pe[line] + f_ro ro[line])` (`mechanical_vibration`), per sample.
    PeRo(Vec<f32>, Vec<f32>),
}

impl KPlan<'_> {
    /// The per-line real factors of a line mask (the twin's `last_undersampling_mask`).
    pub(crate) fn line_mask(&self) -> Option<&[f32]> {
        match self {
            KPlan::Mul(Factors::Real(m), Per::Line, _) => Some(m),
            _ => None,
        }
    }
}

pub(crate) const C: f32 = (-std::f64::consts::TAU) as f32;

impl Phase {
    #[cfg(feature = "cuda")]
    pub(crate) fn lines(&self) -> usize {
        match self {
            Phase::Shift(d) => d.len(),
            Phase::PeRo(pe, _) => pe.len(),
        }
    }

    /// The `lines x w` table the host multiplies by.
    pub(crate) fn table(&self, h: usize, w: usize, threads: usize) -> Result<Vec<C32>> {
        let fx = centred_freqs(w);
        match self {
            Phase::Shift(d) => ramp(d.len(), w, |l, x| C * fx[x] * d[l], threads),
            Phase::PeRo(pe, ro) => {
                let fy = centred_freqs(h);
                let phase = |l: usize, x: usize| C * (fy[l % h] * pe[l] + fx[x] * ro[l]);
                ramp(pe.len(), w, phase, threads)
            }
        }
    }
}

/// What a multiplier op does.
pub(crate) enum KPlan<'a> {
    /// Return before any transform (`Done`: the complexified input; `Identity`: `x`).
    Skip(Applied),
    Mul(Factors, Per, Domain),
    Ramp(Phase),
    /// D4's Bernoulli point mask through k-space: point `i` kept when the draw's uniform `i` is
    /// below `thr[i]`, then the `rows x cols` centre block kept.
    Bernoulli {
        thr: Vec<f32>,
        u: Src<'a>,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
    },
}

/// `plan` on `buf` on the host.
pub(crate) fn run(ctx: &Ctx, buf: &mut [C32], plan: KPlan) -> Result<Applied> {
    let [_, _, h, w] = ctx.shape;
    match plan {
        KPlan::Skip(a) => Ok(a),
        KPlan::Mul(m, per, Domain::Always) => {
            through_kspace(ctx, buf, m.as_mul(), per)?;
            Ok(Applied::Computed)
        }
        KPlan::Mul(m, per, Domain::UnlessOne) => {
            through_kspace_unless_one(ctx, buf, m.as_mul(), per)
        }
        KPlan::Mul(m, per, Domain::Image) => {
            scale(buf, ctx.shape, m.as_mul(), per, ctx.threads)?;
            Ok(Applied::Computed)
        }
        KPlan::Ramp(p) => {
            let t = p.table(h, w, ctx.threads)?;
            through_kspace(ctx, buf, Mul::Complex(&t), Per::Point)?;
            Ok(Applied::Computed)
        }
        KPlan::Bernoulli { thr, u, rows, cols } => {
            let mut m = vec![0f32; h * w];
            u.fill(0, &mut m)?;
            bernoulli::threshold_box(&mut m, &thr, w, rows, cols);
            through_kspace(ctx, buf, Mul::Real(&m), Per::Point)?;
            Ok(Applied::Computed)
        }
    }
}

/// A plan op's host kernel: its `*_plan`, run on `buf`.
macro_rules! host {
    ($( $f:ident($t:ty) = $plan:ident ),* $(,)?) => {$(
        fn $f(o: &$t, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
            super::kplan::run(ctx, buf, $plan(o, ctx)?)
        }
    )*};
}
pub(crate) use host;
