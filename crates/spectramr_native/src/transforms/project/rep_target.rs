//! `RepetitionTarget`: each served repetition group's input and NEX target (`_nex_target` past its
//! decisions), written as the private `p_input` and `p_target` `(S, C, H, W)` for a later head.
//!
//! The input is served position 0 (load position `p_order[0]`). The target follows the source's
//! decision `p_loo` (`sample::repetition`), its only input on that question (NN17: the source owns
//! the skip rules and the leave-one-out decision and notes it): `input` copies the input; otherwise
//! `kernels::repetition::target::value` under `target_mode`, the input left out under `exclude`, a
//! `rep_pair` target being served position 1. The stage consumes the stack, `p_order`, `p_loo`
//! and `p_context`; `p_coil_axis` stays for the layout.
//!
//! Raised: a missing or unknown `p_loo`, a decision the served set contradicts (`exclude` with fewer
//! repetitions than the mode needs; `rep_pair` without `exclude`), a group without `target_mode`.
//! An absent group passes. Equivalence: bitwise the family's target before M8d-3. Peak memory: the
//! stack, the kept alignments and the target; the input is the stack's own buffer cut to its first
//! block when served position 0 leads the stack, else a copy.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::repetition::phase_align;
use super::super::super::kernels::repetition::target::value;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::repetition::{
    AS_INPUT, CONTEXT, EXCLUDE, INCLUDE, INPUT, LOO, ORDER, TARGET, TargetMode, key,
};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::stage::{Stage, StageCtx, StageSpec};
use super::rep_group::{drop_keys, order, prefixes, present, stack_shape};
use num_complex::Complex;
use std::rc::Rc;

const STAGE: &str = "RepetitionTarget";

pub struct RepetitionTarget {
    groups: Vec<String>,
    mode: Option<TargetMode>,
}

impl StageSpec for RepetitionTarget {
    const SPEC: Spec = Spec {
        name: STAGE,
        options: &[
            Opt::required("groups", Ty::Texts),
            Opt::optional("target_mode", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let groups = prefixes(a, STAGE)?;
        let mode = match a.optional("target_mode")? {
            None => None,
            Some(Meta::Str(t)) => Some(TargetMode::parse(t).ok_or_else(|| {
                Refusal::owner(
                    Class::Value,
                    format!("{STAGE} target_mode={t:?} is not a NEX target"),
                )
            })?),
            Some(_) => return Err(a.wrong_value("target_mode")),
        };
        Ok(RepetitionTarget { groups, mode })
    }
}

/// `p_loo`, removed: `None` for a target that is the input, else whether it excludes the input.
fn decision(s: &mut Subject<'_>, p: &str) -> Result<Option<bool>> {
    let k = key(p, LOO);
    match s.remove(&k) {
        Ok(Entry::Meta(Meta::Str(t))) if t == AS_INPUT => Ok(None),
        Ok(Entry::Meta(Meta::Str(t))) if t == INCLUDE => Ok(Some(false)),
        Ok(Entry::Meta(Meta::Str(t))) if t == EXCLUDE => Ok(Some(true)),
        Ok(v) => Err(Error::Value(format!(
            "{STAGE}: {k:?} must be 'input', 'include' or 'exclude', got {v:?}"
        ))),
        Err(_) => Err(Error::Value(format!(
            "{STAGE}: the group {p:?} was served without its target decision {k:?}"
        ))),
    }
}

fn image(a: Array<'static>) -> Result<Entry<'static>> {
    Ok(Entry::Image(Image::new(
        a,
        None,
        Kind::Scalar,
        Domain::Image,
    )?))
}

/// The owned values of `a` as `E` (a borrowed array is copied).
fn owned<E: PlaneElem + Clone>(a: Array<'_>) -> Result<Vec<E>> {
    let mut d = a.into_data();
    let c = E::peek_mut(&mut d)
        .ok_or_else(|| Error::Type(format!("{STAGE}: the stack is not {}", E::DTYPE.name())))?;
    Ok(std::mem::take(c).into_owned())
}

/// The input and target `(S, C, H, W)` of `stack` `(N S, C, H, W)` in load order. When the input
/// is the stack's first block, the stack's own buffer, cut to that block, becomes the input.
fn compute<T: Real>(
    stack: Array<'_>,
    o: &[usize],
    s4: [usize; 4],
    nex: Option<(TargetMode, bool)>,
) -> Result<(Array<'static>, Array<'static>)>
where
    Complex<T>: PlaneElem,
{
    let len = s4.iter().product::<usize>();
    let (copied, target) = {
        let z = stack.view::<Complex<T>>()?;
        let views: Vec<&[Complex<T>]> = o.iter().map(|&i| &z[i * len..(i + 1) * len]).collect();
        let target = match nex {
            None => None,
            Some((mode, exclude)) => {
                let plane = s4[2] * s4[3];
                let mut aligned = |j: usize| Ok(Rc::new(phase_align(views[j], views[0], plane)?));
                Some(Rc::unwrap_or_clone(value(
                    mode.nex(1),
                    &views,
                    exclude,
                    &mut aligned,
                )?))
            }
        };
        ((o[0] != 0).then(|| views[0].to_vec()), target)
    };
    let input = match copied {
        Some(v) => v,
        None => {
            let mut v = owned::<Complex<T>>(stack)?;
            v.truncate(len);
            v.shrink_to_fit();
            v
        }
    };
    let target = target.unwrap_or_else(|| input.clone());
    Ok((Array::owned(&s4, input)?, Array::owned(&s4, target)?))
}

impl RepetitionTarget {
    fn one(&self, s: &mut Subject<'_>, p: &str) -> Result<()> {
        let o = order(s, STAGE, p)?;
        let n = o.len();
        let (dt, s4) = stack_shape(s, STAGE, p, n)?;
        let Some(mode) = self.mode else {
            return Err(Error::Value(format!(
                "{STAGE}: the group {p:?} was served and no target_mode was given"
            )));
        };
        let nex = match decision(s, p)? {
            None => None,
            Some(exclude) => {
                let min = mode.loo_minimum();
                if (exclude && n < min) || (mode == TargetMode::RepPair && !exclude) {
                    return Err(Error::Value(format!(
                        "{STAGE}: the source's decision exclude={exclude} contradicts the {n} \
                         served repetitions of {p:?} under target_mode={mode:?} (leave-one-out \
                         needs >= {min}; rep_pair always leaves the input out)"
                    )));
                }
                Some((mode, exclude))
            }
        };
        let stack = s.image_mut(p)?.take_data()?;
        let (input, target) = match dt {
            DType::C64 => compute::<f32>(stack, &o, s4, nex)?,
            _ => compute::<f64>(stack, &o, s4, nex)?,
        };
        s.insert(key(p, INPUT), image(input)?);
        s.insert(key(p, TARGET), image(target)?);
        drop_keys(s, &[p.to_owned(), key(p, ORDER), key(p, CONTEXT)])
    }
}

impl Stage for RepetitionTarget {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for p in &self.groups {
            if present(s, STAGE, p)? {
                self.one(s, p)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_rep_target.rs"]
mod tests;
