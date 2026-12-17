//! `RepetitionAverage`: the NEX merge of a repetition group as a stage. The
//! k-space image `key` holds the group's `count` repetitions concatenated along its first axis,
//! `(N S, C, H, W)`, `count` naming the subject's int stamp `N`; the stage replaces it by their
//! merge `(S, C, H, W)`, kind, domain and affine kept.
//!
//! - `mode: phase_aligned` (`load_kspace_volume`'s `nex_merge`): every repetition phase-aligned
//!   onto the first, then the mean (`kernels::repetition::combine`).
//! - `mode: mean`: the plain mean (`kernels::repetition::mean`).
//!
//! The order is the arithmetic: aligning after the mean is a different value (pinned by a test).
//! Equivalence: bitwise the `kernels::repetition` reductions on the same operands in the same
//! order. Peak memory: the stack and the merge.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::repetition::combine::{Combine, combine, plan};
use super::super::super::kernels::repetition::mean;
use super::super::super::sample::Array;
use super::super::super::sample::Domain;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, StageSpec, put};
use num_complex::Complex;

/// How the repetitions are merged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Merge {
    PhaseAligned,
    Mean,
}

pub struct RepetitionAverage {
    pub mode: Merge,
    pub key: String,
    pub count: String,
}

impl StageSpec for RepetitionAverage {
    const SPEC: Spec = Spec {
        name: "RepetitionAverage",
        options: &[
            Opt::required("mode", Ty::Text),
            Opt::required("key", Ty::Text),
            Opt::required("count", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let mode = match a.text("mode")? {
            "phase_aligned" => Merge::PhaseAligned,
            "mean" => Merge::Mean,
            m => {
                return Err(Refusal::owner(
                    Class::Value,
                    format!("RepetitionAverage mode must be 'phase_aligned' or 'mean', got {m:?}"),
                ));
            }
        };
        Ok(RepetitionAverage {
            mode,
            key: a.text("key")?.to_owned(),
            count: a.text("count")?.to_owned(),
        })
    }
}

/// `x` `(N S, C, H, W)` merged into `(S, C, H, W)`.
fn merged<T: Real>(x: &Array<'_>, n: usize, mode: Merge) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let &[ns, c, h, w] = x.shape() else {
        return Err(Error::Value(format!(
            "RepetitionAverage needs a (N*S, C, H, W) k-space, got {:?}",
            x.shape()
        )));
    };
    if n == 0 || !ns.is_multiple_of(n) || ns * c * h * w == 0 {
        return Err(Error::Value(format!(
            "RepetitionAverage: {:?} does not hold {n} equal non-empty repetitions",
            x.shape()
        )));
    }
    let s = ns / n;
    let all = x.view::<Complex<T>>()?;
    let reps: Vec<&[Complex<T>]> = all.chunks_exact(s * c * h * w).collect();
    let out = match mode {
        Merge::PhaseAligned => {
            let spec = Combine::default();
            combine(&reps, [s, c, h, w], &spec, &plan(n, &spec, false)?, 1)?
        }
        Merge::Mean => mean(&reps)?,
    };
    Array::owned(&[s, c, h, w], out)
}

impl Stage for RepetitionAverage {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let stamp = if let Some(Entry::Meta(Meta::Int(n))) = s.get(&self.count) {
            usize::try_from(*n).ok().filter(|&n| n > 0)
        } else {
            None
        };
        let n = stamp.ok_or_else(|| {
            Error::Value(format!(
                "RepetitionAverage: {:?} must be a positive int stamp",
                self.count
            ))
        })?;
        let img = s.image(&self.key)?;
        if img.domain != Domain::KSpace {
            return Err(Error::Value(format!(
                "RepetitionAverage: {:?} is not a k-space image",
                self.key
            )));
        }
        let x = img.data();
        let out = if x.dtype() == DType::C64 {
            merged::<f32>(x, n, self.mode)?
        } else if x.dtype() == DType::C128 {
            merged::<f64>(x, n, self.mode)?
        } else {
            return Err(Error::Type(format!(
                "RepetitionAverage: {:?} held as {}",
                self.key,
                x.dtype().name()
            )));
        };
        put(s, &self.key, out)
    }
}

#[cfg(test)]
#[path = "repetition_tests.rs"]
mod tests;
