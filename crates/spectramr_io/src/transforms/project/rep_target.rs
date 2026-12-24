//! `RepetitionTarget`: each served repetition group's input and NEX target (`_nex_target` past its
//! decisions). For the `public` group (M4Raw's single route) they are `input` and `target`, with
//! the extras and the n2n stack (`rep_extras`); every other group gets the private `p_input` and
//! `p_target` `(S, C, H, W)` for a later head.
//!
//! The input is served position 0 (load position `p_order[0]`). The target follows the source's
//! decision `p_loo` (`sample::repetition`), its only input on that question (NN17: the source owns
//! the skip rules and the leave-one-out decision and notes it): `input` shares the input's buffer, `stack`
//! serves `kspace_reps` in its place (the public group only); otherwise
//! `kernels::repetition::target::value` under `target_mode`, the input left out under `exclude`,
//! a `rep_pair` target being served position `p_pair`. One alignment per repetition is computed
//! and shared by the target and the extras. The stage consumes the stack, `p_order`, `p_pair`,
//! `p_loo` and `p_context`, and reads the private bool `combine` for the stack's shape.
//!
//! Raised: no group served, a missing or unknown `p_loo`, a decision the served set contradicts
//! (`exclude` with fewer repetitions than the mode needs; `rep_pair` without `exclude`; `stack` on a
//! private group), `p_pair` missing under `rep_pair` or served under another mode or out of range,
//! a group without `target_mode`. Refused at build: `public` not among `groups`, extras or
//! `combine` without `public`. Equivalence: bitwise the family's target and extras before M8d-3.
//! Peak memory: the stack, the kept alignments and the outputs; the input is the stack's own buffer
//! cut to its first block when served position 0 leads the stack, else a copy.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::repetition::phase_align;
use super::super::super::kernels::repetition::target::value;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::repetition::{CONTEXT, INPUT, ORDER, TARGET, TargetMode, key};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::stage::concat_role::private;
use super::super::stage::{Stage, StageCtx, StageSpec};
use super::rep_decision::{Decision, decision, pair};
use super::rep_extras::{Extras, extras, stack};
use super::rep_group::{drop_keys, order, prefixes, served, stack_shape};
use num_complex::Complex;
use std::rc::Rc;

const STAGE: &str = "RepetitionTarget";

pub struct RepetitionTarget {
    groups: Vec<String>,
    mode: Option<TargetMode>,
    public: Option<String>,
    extras: Extras,
    combine: Option<String>,
}

fn refused(t: String) -> Refusal {
    Refusal::owner(Class::Value, t)
}

fn flag(a: &Args<'_>, k: &'static str) -> std::result::Result<bool, Refusal> {
    match a.optional(k)? {
        None => Ok(false),
        Some(Meta::Bool(b)) => Ok(*b),
        Some(_) => Err(a.wrong_value(k)),
    }
}

fn text(a: &Args<'_>, k: &'static str) -> std::result::Result<Option<String>, Refusal> {
    match a.optional(k)? {
        None => Ok(None),
        Some(Meta::Str(t)) => Ok(Some(t.clone())),
        Some(_) => Err(a.wrong_value(k)),
    }
}

impl StageSpec for RepetitionTarget {
    const SPEC: Spec = Spec {
        name: STAGE,
        options: &[
            Opt::required("groups", Ty::Texts),
            Opt::optional("target_mode", Ty::Text),
            Opt::optional("public", Ty::Text),
            Opt::optional("combine", Ty::Text),
            Opt::optional("alt", Ty::Bool),
            Opt::optional("heldout", Ty::Bool),
            Opt::optional("target_alt", Ty::Bool),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let groups = prefixes(a, STAGE)?;
        let mode = match text(a, "target_mode")? {
            None => None,
            Some(t) => Some(TargetMode::parse(&t).ok_or_else(|| {
                refused(format!("{STAGE} target_mode={t:?} is not a NEX target"))
            })?),
        };
        let extras = Extras {
            alt: flag(a, "alt")?,
            heldout: flag(a, "heldout")?,
            target_alt: flag(a, "target_alt")?,
        };
        let (public, combine) = (text(a, "public")?, text(a, "combine")?);
        if let Some(p) = &public
            && !groups.contains(p)
        {
            return Err(refused(format!(
                "{STAGE} public {p:?} is not one of its groups"
            )));
        }
        if public.is_none() && (extras.any() || combine.is_some()) {
            return Err(refused(format!(
                "{STAGE} serves extras and reads combine for its public group only, and none is named"
            )));
        }
        if let Some(c) = &combine
            && !private(c)
        {
            return Err(refused(format!(
                "{STAGE} combine {c:?} must be a private stamp"
            )));
        }
        Ok(RepetitionTarget {
            groups,
            mode,
            public,
            extras,
            combine,
        })
    }
}

impl RepetitionTarget {
    /// `(groups, target_mode, public, extras, combine)` (the device description's reading).
    pub fn parts(
        &self,
    ) -> (
        &[String],
        Option<TargetMode>,
        Option<&str>,
        Extras,
        Option<&str>,
    ) {
        (
            &self.groups,
            self.mode,
            self.public.as_deref(),
            self.extras,
            self.combine.as_deref(),
        )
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

/// What one group serves: the decision with its mode and pair, the extras, and for the stack
/// whether the coil head combines.
struct Plan {
    nex: Option<(TargetMode, bool, usize)>,
    stack: Option<(bool, bool)>,
    extras: Extras,
}

/// `(key, array)` of every output, the input first, the stack `(N S, C, H, W)` in load order.
fn compute<T: Real>(
    stack_in: Array<'_>,
    o: &[usize],
    s4: [usize; 4],
    plan: &Plan,
) -> Result<Vec<(&'static str, Array<'static>)>>
where
    Complex<T>: PlaneElem,
{
    let (n, len) = (o.len(), s4.iter().product::<usize>());
    let mut out: Vec<(&'static str, Array<'static>)> = Vec::new();
    let (copied, target, reps, more) = {
        let z = stack_in.view::<Complex<T>>()?;
        let views: Vec<&[Complex<T>]> = o.iter().map(|&i| &z[i * len..(i + 1) * len]).collect();
        let mut cache: Vec<Option<Rc<Vec<Complex<T>>>>> = vec![None; n];
        let plane = s4[2] * s4[3];
        let mut aligned = |j: usize| -> Result<Rc<Vec<Complex<T>>>> {
            if let Some(a) = &cache[j] {
                return Ok(Rc::clone(a));
            }
            let a = Rc::new(phase_align(views[j], views[0], plane)?);
            cache[j] = Some(Rc::clone(&a));
            Ok(a)
        };
        let target = match plan.nex {
            None => None,
            Some((mode, exclude, j)) => Some(value(mode.nex(j), &views, exclude, &mut aligned)?),
        };
        let reps = match plan.stack {
            None => None,
            Some((split, combine)) => Some(stack(&views, split, combine, s4, &mut aligned)?),
        };
        let alt = o.iter().position(|&i| i == (o[0] + 1) % n).unwrap_or(0);
        let more = extras(plan.extras, (n, len, alt), &mut aligned)?;
        ((o[0] != 0).then(|| views[0].to_vec()), target, reps, more)
    };
    let input = match copied {
        Some(v) => v,
        None => {
            let mut v = owned::<Complex<T>>(stack_in)?;
            v.truncate(len);
            v.shrink_to_fit();
            v
        }
    };
    let mut input = Array::owned(&s4, input)?;
    if let Some((v, shape)) = reps {
        out.push(("kspace_reps", Array::owned(&shape, v)?));
    } else {
        // A target that is the input shares its buffer, so later stages work on it once.
        let t = match target {
            Some(t) => Array::owned(&s4, Rc::unwrap_or_clone(t))?,
            None => {
                input = input.into_shared();
                input.clone()
            }
        };
        out.push(("target", t));
    }
    out.insert(0, ("input", input));
    for (k, v) in more {
        out.push((k, Array::owned(&s4, Rc::unwrap_or_clone(v))?));
    }
    Ok(out)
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
        let public = self.public.as_deref() == Some(p);
        let d = decision(s, p)?;
        let j = pair(s, p, mode, n, matches!(d, Decision::Value { .. }))?;
        let mut plan = Plan {
            nex: None,
            stack: None,
            extras: Extras::default(),
        };
        match d {
            Decision::Input => {}
            Decision::Stack if public => plan.stack = Some((mode.is_split(), self.combined(s)?)),
            Decision::Stack => {
                return Err(Error::Value(format!(
                    "{STAGE}: the source decided 'stack' for {p:?}, which is not served publicly"
                )));
            }
            Decision::Value { exclude } => {
                let min = mode.loo_minimum();
                if (exclude && n < min) || (mode == TargetMode::RepPair && !exclude) {
                    return Err(Error::Value(format!(
                        "{STAGE}: the source's decision exclude={exclude} contradicts the {n} \
                         served repetitions of {p:?} under target_mode={mode:?} (leave-one-out \
                         needs >= {min}; rep_pair always leaves the input out)"
                    )));
                }
                plan.nex = Some((mode, exclude, j));
            }
        }
        if public {
            plan.extras = self.extras;
        }
        let stack_in = s.image_mut(p)?.take_data()?;
        let outs = match dt {
            DType::C64 => compute::<f32>(stack_in, &o, s4, &plan)?,
            _ => compute::<f64>(stack_in, &o, s4, &plan)?,
        };
        for (k, a) in outs {
            let name = match (public, k) {
                (true, k) => k.to_owned(),
                (false, "input") => key(p, INPUT),
                (false, _) => key(p, TARGET),
            };
            s.insert(name, image(a)?);
        }
        drop_keys(s, &[p.to_owned(), key(p, ORDER), key(p, CONTEXT)])
    }

    /// The private `combine` stamp, read and left for the layout.
    fn combined(&self, s: &Subject<'_>) -> Result<bool> {
        let k = self.combine.as_deref().unwrap_or_default();
        match s.get(k) {
            Some(Entry::Meta(Meta::Bool(b))) => Ok(*b),
            _ => Err(Error::Value(format!(
                "{STAGE}: the stack's shape needs the bool stamp {k:?}"
            ))),
        }
    }
}

impl Stage for RepetitionTarget {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for p in served(s, STAGE, &self.groups)? {
            self.one(s, p)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_rep_target.rs"]
mod tests;
