//! `CoilCombineTransform` at the head, method `phase_reference_rss`: the M4Raw coil combine
//! (`m4raw_dataset._rss_combine` with `_reference_coils`) on every k-space key the family left
//! uncombined, then the `_to_torchio_stacked` layout `(S, C, H, W)` -> `(2, H, W, S)`, as the
//! plan's float.
//!
//! - `reference` names the key the coils are read from, `(S, C, H, W)` complex: one coil per
//!   slice, chosen by `coils::kspace::reference_coils`, its one owner.
//! - A key holds `N` blocks of `S` slices, `(N S, C, H, W)` (the repetition stack: the input, then
//!   the stack's repetitions). Each block is combined with the reference's coils; the blocks are
//!   concatenated on the channel axis, `(2N, H, W, S)`.
//! - `split_key` names a private int stamp the family serves when it stacked two acquisitions on
//!   the coil axis (the cross-contrast `stacked` layout): the coils `[0, n)` and `[n, C)` are
//!   combined each with the reference's coils of that block, and the outputs concatenated on the
//!   channel axis. The stage removes the stamp.
//! - `self_referenced` keys are combined with coils read off themselves (the cross-contrast
//!   `kspace_source`, the source's input, whose phase frame is its own).
//! - `phase_encode_axis` (-1 or -2): the reference's acquired lines per slice, before the combine,
//!   as the uint8 label `acquired_pe_support` `(1, H, W, S)` (`project::acquired`).
//! - A real reference means the family combined nothing (no coil axis): the keys pass. A complex key
//!   beside it refuses.
//!
//! Equivalence: bitwise the family's combine before M8e (the same kernels on the same held
//! operands, the cast to float last). Peak memory: one key, its combine and its layout.

use super::super::super::coils::kspace::{phase_reference_rss, reference_coils};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::fft::FftReal;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elem::Elem;
use super::super::super::sample::args::Args;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::cast_held::as_float;
use super::super::super::sample::concat::cat;
use super::super::super::sample::layout::{PeAxis, reps_stacked};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::{Entry, Meta};
use super::super::super::sample::{Array, Domain, Image, Kind, Subject};
use super::acquired;
use super::coil_head::{HeadMode, dims};
use num_complex::Complex;

/// The label the phase-encode support is served under.
pub const SUPPORT: &str = "acquired_pe_support";

/// The options `phase_reference_rss` reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseRef {
    pub reference: String,
    pub split_key: Option<String>,
    pub self_referenced: Vec<String>,
    /// `phase_encode_axis` given: `true` for -1 (the last axis), `false` for -2.
    pub pe_last: Option<bool>,
}

fn value(text: String) -> Refusal {
    Refusal::owner(Class::Value, text)
}

impl PhaseRef {
    /// The method's options under `mode`; `reference` is refused by name on any other method, and
    /// the others are left unread there, so `Args::finish` refuses them.
    pub fn parse(a: &Args<'_>, mode: HeadMode) -> std::result::Result<Option<PhaseRef>, Refusal> {
        let reference = match (mode, a.optional("reference")?) {
            (HeadMode::PhaseReferenceRss, Some(Meta::Str(k))) => k.clone(),
            (HeadMode::PhaseReferenceRss, _) => {
                return Err(value(
                    "CoilCombineTransform method 'phase_reference_rss' reads its coils off the \
                     key `reference` names, and none is given"
                        .into(),
                ));
            }
            (_, None) => return Ok(None),
            (_, Some(_)) => {
                return Err(value(format!(
                    "CoilCombineTransform reference is read by method 'phase_reference_rss' \
                     only, not {:?}",
                    a.text("method")?
                )));
            }
        };
        let split_key = match a.optional("split_key")? {
            None => None,
            Some(Meta::Str(k)) => Some(k.clone()),
            Some(_) => return Err(a.wrong_value("split_key")),
        };
        let self_referenced = match a.optional("self_referenced")? {
            None => Vec::new(),
            Some(_) => a
                .texts("self_referenced")?
                .into_iter()
                .map(str::to_owned)
                .collect(),
        };
        let pe_last = match a.optional("phase_encode_axis")? {
            None | Some(Meta::None) => None,
            Some(Meta::Int(v)) => {
                let axis = PeAxis::from_declared(Some(*v), "CoilCombineTransform")
                    .map_err(|e| value(e.to_string()))?;
                Some(axis == PeAxis::H)
            }
            Some(_) => return Err(a.wrong_value("phase_encode_axis")),
        };
        Ok(Some(PhaseRef {
            reference,
            split_key,
            self_referenced,
            pe_last,
        }))
    }
}

/// `x` `(N S, C, H, W)` combined block by block with `refs` (one coil per slice of `s4`
/// `(S, C, H, W)`), laid out `(2N, H, W, S)` in the plan's float.
pub fn combined<T>(
    x: &Array<'_>,
    s4: [usize; 4],
    refs: &[usize],
    plan: &PrecisionPlan,
) -> Result<Array<'static>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let [ns, c, h, w] = dims(x)?;
    let s = s4[0];
    if [c, h, w] != [s4[1], s4[2], s4[3]] || s == 0 || !ns.is_multiple_of(s) {
        return Err(Error::Value(format!(
            "phase_reference_rss: {:?} is not whole blocks of the reference's {s4:?}",
            x.shape()
        )));
    }
    let z = x.view::<Complex<T>>()?;
    let mut parts = Vec::with_capacity(2 * ns * h * w);
    for block in z.chunks_exact(s * c * h * w) {
        let k = phase_reference_rss(block, s4, refs, 1)?;
        parts.extend(reps_stacked(&k, [s, 1, h, w])?);
    }
    as_float(Array::owned(&[2 * (ns / s), h, w, s], parts)?, plan)
}

/// Coils `[a, b)` of `x` `(S, C, H, W)`, as `(S, b - a, H, W)`.
fn coils<T: Copy + PlaneElem>(x: &Array<'_>, a: usize, b: usize) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let [s, c, h, w] = dims(x)?;
    let z = x.view::<Complex<T>>()?;
    let plane = h * w;
    let mut out = Vec::with_capacity(s * (b - a) * plane);
    for sl in 0..s {
        out.extend_from_slice(&z[(sl * c + a) * plane..(sl * c + b) * plane]);
    }
    Array::owned(&[s, b - a, h, w], out)
}

/// The reference's coil blocks: each block's `(S, C_b, H, W)` shape and its coils per slice.
type Blocks = Vec<((usize, usize), [usize; 4], Vec<usize>)>;

fn blocks<T>(r: &Array<'_>, split: Option<usize>) -> Result<Blocks>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let [s, c, h, w] = dims(r)?;
    let cuts = match split {
        None => vec![(0, c)],
        Some(n) if n > 0 && n < c => vec![(0, n), (n, c)],
        Some(n) => {
            return Err(Error::Value(format!(
                "phase_reference_rss: split {n} is not inside the reference's {c} coils"
            )));
        }
    };
    if let [(0, b)] = cuts[..] {
        let s4 = [s, b, h, w];
        return Ok(vec![(
            (0, b),
            s4,
            reference_coils(r.view::<Complex<T>>()?, s4)?,
        )]);
    }
    cuts.into_iter()
        .map(|(a, b)| {
            let part = coils::<T>(r, a, b)?;
            let s4 = [s, b - a, h, w];
            Ok(((a, b), s4, reference_coils(part.view::<Complex<T>>()?, s4)?))
        })
        .collect()
}

/// `x` combined block of coils by block (one block: `combined` itself).
fn combined_blocks<T>(x: &Array<'_>, b: &Blocks, plan: &PrecisionPlan) -> Result<Array<'static>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    if let [(_, s4, refs)] = b.as_slice() {
        return combined::<T>(x, *s4, refs, plan);
    }
    let outs = b
        .iter()
        .map(|((lo, hi), s4, refs)| combined::<T>(&coils::<T>(x, *lo, *hi)?, *s4, refs, plan))
        .collect::<Result<Vec<_>>>()?;
    cat(&outs.iter().collect::<Vec<_>>())
}

fn support<T: Real + PlaneElem>(r: &Array<'_>, last: bool) -> Result<Image<'static>>
where
    Complex<T>: PlaneElem,
{
    let s4 = dims(r)?;
    let [n, _, h, w] = s4;
    let lines = acquired::lines_slice_major(r.view::<Complex<T>>()?, s4, last);
    let plane = acquired::support_plane(&lines, [h, w, n], last, 1u8, 0u8);
    Image::new(
        Array::owned(&[1, h, w, n], plane)?,
        None,
        Kind::Label,
        Domain::Image,
    )
}

fn split_of(s: &mut Subject<'_>, key: Option<&String>) -> Result<Option<usize>> {
    let Some(key) = key.filter(|k| s.contains(k)) else {
        return Ok(None);
    };
    match s.remove(key)? {
        Entry::Meta(Meta::Int(n)) => usize::try_from(n)
            .map(Some)
            .map_err(|_| Error::Value(format!("phase_reference_rss: {key:?} is {n}"))),
        _ => Err(Error::Value(format!(
            "phase_reference_rss: {key:?} must be an int stamp"
        ))),
    }
}

fn each<T>(s: &mut Subject<'_>, keys: &[String], p: &PhaseRef, plan: &PrecisionPlan) -> Result<()>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let split = split_of(s, p.split_key.as_ref())?;
    let r = s.image(&p.reference)?.data();
    let b = blocks::<T>(r, split)?;
    if let Some(last) = p.pe_last {
        // Read before the combine replaces the reference.
        let label = support::<T>(r, last)?;
        s.insert(SUPPORT.into(), Entry::Image(label));
    }
    let own = keys.iter().map(|k| (k, false));
    for (key, self_ref) in own.chain(p.self_referenced.iter().map(|k| (k, true))) {
        if !s.contains(key) {
            continue;
        }
        let x = s.image(key)?.data();
        let out = if self_ref {
            combined_blocks::<T>(x, &blocks::<T>(x, None)?, plan)?
        } else {
            combined_blocks::<T>(x, &b, plan)?
        };
        s.image_mut(key)?.replace_data(out)?;
    }
    Ok(())
}

/// The method on `keys` and `p.self_referenced` of `s`, the coils read off `p.reference`.
pub fn apply(
    s: &mut Subject<'_>,
    keys: &[String],
    p: &PhaseRef,
    plan: &PrecisionPlan,
) -> Result<()> {
    let reference = &p.reference;
    let dt = s.image(reference)?.data().dtype();
    if !dt.is_complex() {
        let complex = keys
            .iter()
            .chain(&p.self_referenced)
            .filter(|k| s.contains(k))
            .find(|k| s.image(k).is_ok_and(|i| i.data().dtype().is_complex()));
        return match complex {
            Some(k) => Err(Error::Value(format!(
                "phase_reference_rss: {k:?} is complex k-space but the reference {reference:?} \
                 is already combined"
            ))),
            None => Ok(()),
        };
    }
    match dt {
        DType::C64 => each::<f32>(s, keys, p, plan),
        DType::C128 => each::<f64>(s, keys, p, plan),
        d => Err(Error::Unsupported(format!(
            "phase_reference_rss of {}",
            d.name()
        ))),
    }
}

#[cfg(test)]
#[path = "tests_coil_head_phase_ref.rs"]
mod tests;
