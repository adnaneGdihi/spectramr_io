//! Closed-form signal of `MultiPhysicsBlochLayer` (`infrastructure/physics/multi_physics_bloch.py`,
//! the one Bloch owner): spin echo, inversion recovery, gradient echo and diffusion weighted, each
//! `clamp(0, 1)`, then the volume's min-max normalisation. Times are ms in, seconds inside, as the
//! owner (`t1 >= 10 ms`, `t2 >= 1 ms`, `eps = 1e-6`).
//!
//! Equivalence: float32 operation order as torch's (ms to s by a float32 division, `x / (t + eps)`
//! before `exp`). The exponentials are libm here and SLEEF in torch, so each may differ by an ulp;
//! the tests bound the difference at `1e-5` relative. The owner's `torch.where` evaluates all four
//! sequences and selects one; this kernel evaluates only the selected one, so the output bytes
//! agree wherever the owner's selected branch is finite.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::core::scoped_par;

const EPS: f32 = 1e-6;
const SMALL_DENOM: f32 = 1e-4;

/// The four sequence types, named as the owner's `contrast_type` strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contrast {
    SpinEcho,
    InversionRecovery,
    GradientEcho,
    DiffusionWeighted,
}

impl Contrast {
    /// The owner's transform map (`synthetic_lesion.py`): exactly these four names. Any other
    /// name raises by name; the owner maps it silently to spin echo (a listed Python defect).
    pub fn from_name(name: &str) -> Result<Self> {
        const NAMES: Names<Contrast> = Names::pairs(
            &[
                ("spin_echo", Contrast::SpinEcho),
                ("inversion_recovery", Contrast::InversionRecovery),
                ("gradient_echo", Contrast::GradientEcho),
                ("diffusion_weighted", Contrast::DiffusionWeighted),
            ],
            "unknown contrast_type {name:?}; the Bloch synthesis knows spin_echo, \
             inversion_recovery, gradient_echo and diffusion_weighted.",
            List::Plain,
        );
        Ok(NAMES.parse(name)?)
    }

    /// The owner's sequence codes (`SEQ_SPIN_ECHO` 0 ... `SEQ_DIFFUSION_WEIGHTED` 3).
    pub fn from_code(code: i64) -> Result<Self> {
        Ok(match code {
            0 => Self::SpinEcho,
            1 => Self::InversionRecovery,
            2 => Self::GradientEcho,
            3 => Self::DiffusionWeighted,
            other => {
                return Err(Error::Value(format!(
                    "unknown Bloch sequence code {other}; the codes are 0 to 3."
                )));
            }
        })
    }

    /// The owner's inference when `contrast_type` is absent: `TI > 100 ms` is inversion
    /// recovery, `TE > 50 ms` spin echo, otherwise gradient echo.
    pub fn infer(ti_ms: f32, te_ms: f32) -> Self {
        if ti_ms / 1000.0 > 0.1 {
            Self::InversionRecovery
        } else if te_ms / 1000.0 > 0.05 {
            Self::SpinEcho
        } else {
            Self::GradientEcho
        }
    }
}

/// The sequence parameters of one call: `alpha` is the owner's post-epsilon flip angle in radians
/// (`|flip| + 1e-6`); `b_value` in s/mm^2; `adc` in mm^2/s (the owner's default `0.8e-3`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seq {
    pub tr_ms: f32,
    pub te_ms: f32,
    pub ti_ms: f32,
    pub alpha: f32,
    pub b_value: f32,
    pub adc: f32,
}

/// The owner's `(TR, t1)` and `(TE, t2)` ratios in float32, with the owner's clamps.
fn decay(tr_ms: f32, te_ms: f32, t1_ms: f32, t2_ms: f32) -> (f32, f32) {
    let t1 = t1_ms.max(10.0) / 1000.0;
    let t2 = t2_ms.max(1.0) / 1000.0;
    let e1 = (-(tr_ms / 1000.0) / (t1 + EPS)).exp();
    let e2 = (-(te_ms / 1000.0) / (t2 + EPS)).exp();
    (e1, e2)
}

/// One voxel's signal, `clamp(0, 1)` as the owner.
fn voxel(c: Contrast, rho: f32, t1_ms: f32, t2_ms: f32, p: &Seq) -> f32 {
    let (e1, e2) = decay(p.tr_ms, p.te_ms, t1_ms, t2_ms);
    let s = match c {
        Contrast::SpinEcho => rho * (1.0 - e1) * e2,
        Contrast::DiffusionWeighted => rho * (1.0 - e1) * e2 * (-p.b_value * p.adc).exp(),
        Contrast::InversionRecovery => {
            let t1 = t1_ms.max(10.0) / 1000.0;
            let e_ti = (-(p.ti_ms / 1000.0) / (t1 + EPS)).exp();
            rho * (1.0 - 2.0 * e_ti + e1).abs() * e2
        }
        Contrast::GradientEcho => {
            let t1 = t1_ms.max(10.0) / 1000.0;
            let denom = 1.0 - p.alpha.cos() * e1;
            let gre = if denom.abs() < SMALL_DENOM {
                p.alpha * ((p.tr_ms / 1000.0) / (t1 + EPS)) * e2
            } else {
                (p.alpha.sin() * (1.0 - e1)) / (denom + 1e-8) * e2
            };
            rho * gre
        }
    };
    s.clamp(0.0, 1.0)
}

/// Synthesises the signal of each voxel into `out` (same length as the tissue slices).
pub fn synthesize(
    c: Contrast,
    rho: &[f32],
    t1_ms: &[f32],
    t2_ms: &[f32],
    p: &Seq,
    out: &mut [f32],
) {
    for (((o, &r), &t1), &t2) in out.iter_mut().zip(rho).zip(t1_ms).zip(t2_ms) {
        *o = voxel(c, r, t1, t2, p);
    }
}

/// [`synthesize`] on `threads`: every voxel is independent, so the result is bitwise the same.
pub fn synthesize_threads(
    c: Contrast,
    rho: &[f32],
    t1_ms: &[f32],
    t2_ms: &[f32],
    p: &Seq,
    out: &mut [f32],
    threads: usize,
) -> Result<()> {
    const UNIT: usize = 4096;
    let t = scoped_par::threads_for(std::mem::size_of_val(out) * 4, threads);
    scoped_par::try_for_each_run(out, UNIT, t, |first, run| -> Result<()> {
        let at = first * UNIT;
        let it = run
            .iter_mut()
            .zip(&rho[at..])
            .zip(&t1_ms[at..])
            .zip(&t2_ms[at..]);
        for (((o, &r), &t1), &t2) in it {
            *o = voxel(c, r, t1, t2, p);
        }
        Ok(())
    })
}

/// The owner's `_normalize_signal`: min-max over the volume, unless the range is below `eps`,
/// in which case the signal is clamped to `[0, 1]`; the denominator is at least `0.01`.
pub fn normalize(sig: &mut [f32]) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in sig.iter() {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if hi - lo < EPS {
        for v in sig.iter_mut() {
            *v = crate::kernels::math::canon::canon(v.clamp(0.0, 1.0));
        }
        return;
    }
    let den = (hi - lo).max(0.01);
    for v in sig.iter_mut() {
        *v = crate::kernels::math::canon::canon((*v - lo) / den);
    }
}
