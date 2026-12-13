//! `DoubleAngleB1`: the double-angle B1 map (`bart_dataset._b1_map_from_dam`) from a real recon
//! `(C, H, W, D)` whose channels hold the flip measurements: `arccos(clamp(|S_1| / (2 |S_0| +
//! 1e-8), -1, 1)) / alpha` as a new image `output` of shape `(1, H, W, D)` in the recon's dtype,
//! with `S_0` channel 0 and `S_1` channel `stride`. The source stamps `[flip count, stride]` per
//! item under `layout` (the channel stride of the flip role is a fact of the file, not of the
//! arm); the stage consumes that field and refuses a layout whose `count * stride` channels the
//! recon does not hold. No `flip_deg` (absent or None) means the arm derives no map
//! (`b1_from_dam` false; the schema refuses the flag without a positive angle), so a stamped
//! layout without an angle raises. A given angle is validated here alone (positive, finite).
//! A head of `bart_kspace`.
//!
//! Equivalence: the family's former inline computation (same operations, same order, in the
//! recon's precision) with `acos` from the crate's one owner (`kernels::math::acos`, libm's port,
//! not the platform libm) and NaN written as the canonical byte. Peak memory: the output map.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::acos::{acos_f32, acos_f64};
use super::super::super::kernels::math::canon::canon;
use super::super::super::sample::Array;
use super::super::super::sample::Kind;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, StageSpec, image_like};

pub struct DoubleAngleB1 {
    pub(crate) key: String,
    pub(crate) output: String,
    pub(crate) layout: String,
    /// The nominal flip angle in degrees, or None for no map.
    pub(crate) flip_deg: Option<f64>,
}

impl StageSpec for DoubleAngleB1 {
    const SPEC: Spec = Spec {
        name: "DoubleAngleB1",
        options: &[
            Opt::required("key", Ty::Text),
            Opt::required("output", Ty::Text),
            Opt::required("layout", Ty::Text),
            Opt::optional("flip_deg", Ty::Maybe(&Ty::Number)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let flip_deg = match a.optional("flip_deg")? {
            None | Some(Meta::None) => None,
            Some(_) => {
                let f = a.number("flip_deg")?;
                if !(f.is_finite() && f > 0.0) {
                    return Err(a.wrong_value("flip_deg"));
                }
                Some(f)
            }
        };
        Ok(DoubleAngleB1 {
            key: a.text("key")?.to_owned(),
            output: a.text("output")?.to_owned(),
            layout: a.text("layout")?.to_owned(),
            flip_deg,
        })
    }
}

/// `[flip count, channel stride]` from the stamped field.
fn layout(name: &str, e: Option<Entry<'_>>) -> Result<(usize, usize)> {
    match e {
        Some(Entry::Meta(m)) => layout_meta(name, Some(&m)),
        _ => layout_meta(name, None),
    }
}

/// A stamped layout on an arm that derives no map.
pub(crate) fn stamped_without_angle(layout: &str) -> Error {
    Error::Value(format!(
        "DoubleAngleB1: the item stamps {layout:?} but no flip_deg was given"
    ))
}

/// The host's refusal of fewer than two flip measurements.
pub(crate) fn check_count(count: usize) -> Result<()> {
    if count < 2 {
        return Err(Error::Value(format!(
            "bart.b1_from_dam requires >= 2 flip measurements; got {count} along the 'flip' axis."
        )));
    }
    Ok(())
}

/// The host's refusal of a recon of per-item shape `sh` that cannot hold the layout.
pub(crate) fn check_layout(key: &str, (count, stride): (usize, usize), sh: &[usize]) -> Result<()> {
    let span = count.checked_mul(stride);
    if sh.len() != 4 || stride == 0 || span.is_none_or(|n| n > sh[0]) {
        return Err(Error::Value(format!(
            "DoubleAngleB1: {key:?} of shape {sh:?} holds no {count} flip channels at stride \
             {stride}"
        )));
    }
    Ok(())
}

/// [`layout`] of the stamped value itself (the device stage reads it off the item's meta).
pub(crate) fn layout_meta(name: &str, m: Option<&Meta>) -> Result<(usize, usize)> {
    let bad = || {
        Error::Value(format!(
            "DoubleAngleB1 reads [flip count, stride] under {name:?}"
        ))
    };
    let Some(Meta::List(v)) = m else {
        return Err(bad());
    };
    let int = |m: &Meta| match m {
        Meta::Int(i) => usize::try_from(*i).ok(),
        _ => None,
    };
    match v.as_slice() {
        [c, s] => Ok((int(c).ok_or_else(bad)?, int(s).ok_or_else(bad)?)),
        _ => Err(bad()),
    }
}

fn dam<T: Real>(s0: &[T], s1: &[T], deg: f64, acos: fn(T) -> T) -> Vec<T> {
    let alpha = T::from_f64(deg.to_radians());
    let (two, eps, one) = (T::from_f64(2.0), T::from_f64(1e-8), T::from_f64(1.0));
    s0.iter()
        .zip(s1)
        .map(|(&a, &b)| {
            let q = b / (two * a + eps);
            // torch's clamp: NaN passes through.
            let q = if q < T::ZERO - one {
                T::ZERO - one
            } else if q > one {
                one
            } else {
                q
            };
            canon(acos(q) / alpha)
        })
        .collect()
}

impl Stage for DoubleAngleB1 {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let field = s
            .contains(&self.layout)
            .then(|| s.remove(&self.layout))
            .transpose()?;
        let Some(deg) = self.flip_deg else {
            // No angle means the arm derived no map; a stamped layout then contradicts it.
            return match field {
                None => Ok(()),
                Some(_) => Err(stamped_without_angle(&self.layout)),
            };
        };
        let (count, stride) = layout(&self.layout, field)?;
        check_count(count)?;
        let recon = s.image(&self.key)?;
        let a = recon.data();
        let sh = a.shape();
        check_layout(&self.key, (count, stride), sh)?;
        let plane = sh[1] * sh[2] * sh[3];
        let one = [1, sh[1], sh[2], sh[3]];
        let (a0, a1) = (0..plane, stride * plane..(stride + 1) * plane);
        let map = match a.dtype() {
            DType::F32 => {
                let v = a.view::<f32>()?;
                Array::owned(&one, dam(&v[a0], &v[a1], deg, acos_f32))?
            }
            DType::F64 => {
                let v = a.view::<f64>()?;
                Array::owned(&one, dam(&v[a0], &v[a1], deg, acos_f64))?
            }
            d @ (DType::Bool
            | DType::I8
            | DType::U8
            | DType::I16
            | DType::U16
            | DType::I32
            | DType::U32
            | DType::I64
            | DType::U64
            | DType::F16
            | DType::BF16
            | DType::C64
            | DType::C128) => {
                return Err(Error::Unsupported(format!(
                    "DoubleAngleB1 of a {} recon",
                    d.name()
                )));
            }
        };
        let entry = image_like(map, recon, Kind::Scalar)?;
        s.insert(self.output.clone(), entry);
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_double_angle_b1.rs"]
mod tests;
