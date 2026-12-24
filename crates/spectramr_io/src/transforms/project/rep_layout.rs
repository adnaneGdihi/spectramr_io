//! `RepetitionLayout`: M4Raw's float layout of the complex `(S, C, H, W)` k-space keys `keys`
//! (`_to_torchio_stacked`, `sample::layout::reps_stacked`: `(2 C, H, W, S)`), cast to the plan's
//! float dtype, unless the coil head combines them. That is the source's private bool `combine`,
//! which the stage removes; with it set the keys stay complex for the coil head. Without the stamp
//! the stage passes (an item served already laid out); a key absent from the item is skipped, and
//! the stamp with none of the keys raises (a layout placed before the head that writes them).
//!
//! Equivalence: bitwise the family's layout before M8d-3. Peak memory: one key and its layout.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::math::Real;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::cast_held::as_float;
use super::super::super::sample::layout::reps_stacked;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::stage::concat_role::private;
use super::super::stage::{Stage, StageCtx, StageSpec};
use super::rep_group::take_bool;
use super::rep_register::distinct_keys;
use num_complex::Complex;

const STAGE: &str = "RepetitionLayout";

pub struct RepetitionLayout {
    keys: Vec<String>,
    combine: String,
    plan: PrecisionPlan,
}

impl StageSpec for RepetitionLayout {
    const SPEC: Spec = Spec {
        name: STAGE,
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("combine", Ty::Text),
            Opt::required("precision_mode", Ty::Text),
            Opt::optional("compute", Ty::Maybe(&Ty::Text)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let keys = distinct_keys(a, STAGE)?;
        let combine = a.text("combine")?.to_owned();
        if !private(&combine) {
            return Err(Refusal::owner(
                Class::Value,
                format!(
                    "{STAGE} combine {combine:?} must be a private stamp (a leading underscore)"
                ),
            ));
        }
        let compute = match a.optional("compute")? {
            None | Some(Meta::None) => None,
            Some(Meta::Str(n)) => Some(n.as_str()),
            Some(_) => return Err(a.wrong_value("compute")),
        };
        let plan =
            PrecisionPlan::named(a.text("precision_mode")?, compute).map_err(Refusal::of_error)?;
        Ok(RepetitionLayout {
            keys,
            combine,
            plan,
        })
    }
}

impl RepetitionLayout {
    /// `(keys, combine, plan)` (the device description's reading).
    pub fn parts(&self) -> (&[String], &str, &PrecisionPlan) {
        (&self.keys, &self.combine, &self.plan)
    }
}

fn laid_out<T: Real + PlaneElem>(x: &Array<'_>, s4: [usize; 4]) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let [s, c, h, w] = s4;
    Array::owned(
        &[2 * c, h, w, s],
        reps_stacked(x.view::<Complex<T>>()?, s4)?,
    )
}

impl Stage for RepetitionLayout {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        if !s.contains(&self.combine) || take_bool(s, &self.combine)? {
            return Ok(());
        }
        if !self.keys.iter().any(|k| s.contains(k)) {
            return Err(Error::Value(format!(
                "{STAGE}: {:?} was served and none of {:?} is there to lay out",
                self.combine, self.keys
            )));
        }
        // Keys that share one buffer are laid out once and share the result.
        let mut done: Vec<(usize, Array<'static>)> = Vec::new();
        for k in &self.keys {
            if !s.contains(k) {
                continue;
            }
            let x = s.image(k)?.data();
            let id = x.share_key();
            if let Some((_, out)) = done.iter().find(|d| Some(d.0) == id) {
                let im = Image::new(out.clone(), None, Kind::Scalar, Domain::Image)?;
                s.insert(k.clone(), Entry::Image(im));
                continue;
            }
            let s4 = match x.shape() {
                &[a, b, c, d] => [a, b, c, d],
                sh => {
                    return Err(Error::Value(format!(
                        "{STAGE}: {k:?} must be (S, C, H, W), got {sh:?}"
                    )));
                }
            };
            let out = match x.dtype() {
                DType::C64 => laid_out::<f32>(x, s4)?,
                DType::C128 => laid_out::<f64>(x, s4)?,
                d => {
                    return Err(Error::Value(format!(
                        "{STAGE}: {k:?} must be complex, got {}",
                        d.name()
                    )));
                }
            };
            let mut out = as_float(out, &self.plan)?;
            if let Some(id) = id {
                out = out.into_shared();
                done.push((id, out.clone()));
            }
            let im = Image::new(out, None, Kind::Scalar, Domain::Image)?;
            s.insert(k.clone(), Entry::Image(im));
        }
        Ok(())
    }
}
