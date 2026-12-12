//! `CoilCombineTransform` at the head, method `rss_image` with `divisors`: the M4Raw triplets'
//! noise-unit image (`m4raw_triplet_dataset._series`, `m4raw_repetition_triplet._image`). Each
//! complex key `(C, H, W, D)` in `keys` becomes its coil RSS (in the image domain when the dataset
//! served k-space), divided by each divisor's value for that key in turn, in the held precision,
//! then cast to the plan's float: `(1, H, W, D)`.
//!
//! - A divisor is a private float stamp (a leading underscore) with one value per key, in key
//!   order; the stage removes it.
//! - The division comes before the cast: under `precision: half` the data is held in float32 and
//!   served in float16, and dividing after the rounding is a different value (pinned by a test).
//! - Refused: divisors under any other method, a public divisor name, a stamp of the wrong length,
//!   a real key.
//!
//! Equivalence: bitwise the triplet families' RSS before M8e-3 (the same `image_rss` on the same
//! held operands, the same divisions in the same order, the cast last). Peak memory: one key, its
//! image and its RSS.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::fft::FftReal;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elem::Elem;
use super::super::super::sample::args::Args;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::cast_held::as_float;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::{Entry, Meta};
use super::super::super::sample::{Array, Subject};
use super::coil_head::{HeadMode, complex_rss, dims, one, owned_vec, put};
use num_complex::Complex;

fn value(text: String) -> Refusal {
    Refusal::owner(Class::Value, text)
}

/// The `divisors` the head reads under `mode`: empty when none are given.
pub fn parse(a: &Args<'_>, mode: HeadMode) -> std::result::Result<Vec<String>, Refusal> {
    let Some(_) = a.optional("divisors")? else {
        return Ok(Vec::new());
    };
    if mode != HeadMode::RssImage {
        return Err(value(format!(
            "CoilCombineTransform divisors are read by method 'rss_image' only, not {:?}",
            a.text("method")?
        )));
    }
    let names: Vec<String> = a
        .texts("divisors")?
        .into_iter()
        .map(str::to_owned)
        .collect();
    if let Some(n) = names.iter().find(|n| !n.starts_with('_')) {
        return Err(value(format!(
            "CoilCombineTransform divisor {n:?} must be a private stamp (a leading underscore): \
             the head removes it"
        )));
    }
    Ok(names)
}

/// The values of divisor stamp `name`, one per key; the stamp is removed.
fn take(s: &mut Subject<'_>, name: &str, n: usize) -> Result<Vec<f64>> {
    match s.remove(name)? {
        Entry::Meta(Meta::Floats { values, .. }) if values.len() == n => Ok(values),
        _ => Err(Error::Value(format!(
            "CoilCombineTransform divisor {name:?} must be {n} floats, one per key"
        ))),
    }
}

fn scaled<T>(
    a: Array<'static>,
    image: bool,
    by: &[f64],
    plan: &PrecisionPlan,
) -> Result<Array<'static>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let s = dims(&a)?;
    let mut r = complex_rss(owned_vec::<Complex<T>>(a)?, s, image)?;
    for d in by {
        let d = <T as Real>::from_f64(*d);
        r.iter_mut().for_each(|v| *v = *v / d);
    }
    as_float(Array::owned(&one(s), r)?, plan)
}

/// The scaled RSS of each of `keys` the subject holds, after the divisor stamps are taken.
pub fn apply(
    s: &mut Subject<'_>,
    keys: &[String],
    divisors: &[String],
    image: bool,
    plan: &PrecisionPlan,
) -> Result<()> {
    let by = divisors
        .iter()
        .map(|d| take(s, d, keys.len()))
        .collect::<Result<Vec<_>>>()?;
    for (i, key) in keys.iter().enumerate() {
        if !s.contains(key) {
            continue;
        }
        let mine: Vec<f64> = by.iter().map(|v| v[i]).collect();
        let dt = s.image(key)?.data().dtype();
        if !matches!(dt, DType::C64 | DType::C128) {
            return Err(Error::Value(format!(
                "CoilCombineTransform divisors scale a complex key's RSS; {key:?} is {}",
                dt.name()
            )));
        }
        let a = s.image_mut(key)?.take_data()?.into_owned();
        let out = match dt {
            DType::C64 => scaled::<f32>(a, image, &mine, plan)?,
            _ => scaled::<f64>(a, image, &mine, plan)?,
        };
        let mut out = out;
        super::coil_head_axes::canon_held(&mut out);
        put(s, key, out)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests_coil_head_scale.rs"]
mod tests;
