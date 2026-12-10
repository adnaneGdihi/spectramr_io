//! `RepetitionRegister` with given shifts: each complex k-space key `(C, H, W, 1)` in `keys` moved
//! in the image domain by its own `(dy, dx)` pixels, read from the private float stamp `shifts`
//! `(len(keys), 2)` in key order, which the stage removes. The move is
//! `m4raw_repetition_triplet._image`'s: `ifft2c`, `kernels::shift::fourier_shift` on every coil with
//! the shift rounded to float32, `fft2c`, in the held precision; a `(0, 0)` shift leaves the key as
//! it is. Estimating the shifts (`m4raw.rs` registration) is not this stage's yet.
//!
//! Refused at build: no key, a key named twice, a public `shifts` name. Raised: a stamp that is not
//! `(len(keys), 2)` floats, a missing key, a key that is not complex k-space `(C, H, W, 1)`.
//!
//! Equivalence: bitwise the repetition triplet family's move before M8d-2 (the same FFTs and ramp
//! on the same held operands). Peak memory: one key and its moved copy.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::shift::fourier_shift;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Array, Domain};
use super::super::stage::concat_role::private;
use super::super::stage::{Stage, StageCtx, StageSpec, put};
use num_complex::Complex;

pub struct RepetitionRegister {
    keys: Vec<String>,
    shifts: String,
}

fn refused(text: String) -> Refusal {
    Refusal::owner(Class::Value, text)
}

/// The keys of a k-space stage: at least one, none twice.
pub fn distinct_keys(a: &Args<'_>, stage: &str) -> std::result::Result<Vec<String>, Refusal> {
    let keys: Vec<String> = a.texts("keys")?.into_iter().map(str::to_owned).collect();
    if keys.is_empty() {
        return Err(refused(format!("{stage} needs at least one key")));
    }
    if let Some(k) = keys
        .iter()
        .enumerate()
        .find_map(|(i, k)| keys[..i].contains(k).then_some(k))
    {
        return Err(refused(format!("{stage} names key {k:?} twice")));
    }
    Ok(keys)
}

impl StageSpec for RepetitionRegister {
    const SPEC: Spec = Spec {
        name: "RepetitionRegister",
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("shifts", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let keys = distinct_keys(a, "RepetitionRegister")?;
        let shifts = a.text("shifts")?.to_owned();
        if !private(&shifts) {
            return Err(refused(format!(
                "RepetitionRegister shifts {shifts:?} must be a private stamp (a leading \
                 underscore): the stage removes it"
            )));
        }
        Ok(RepetitionRegister { keys, shifts })
    }
}

/// The held dtype and `(C, H, W)` of complex k-space key `key` `(C, H, W, 1)`.
pub fn kspace_key(s: &Subject<'_>, stage: &str, key: &str) -> Result<(DType, [usize; 3])> {
    let img = s.image(key)?;
    let x = img.data();
    let dt = x.dtype();
    match (img.domain, dt, x.shape()) {
        (Domain::KSpace, DType::C64 | DType::C128, &[c, h, w, 1]) => Ok((dt, [c, h, w])),
        _ => Err(Error::Value(format!(
            "{stage}: {key:?} must be complex k-space (C, H, W, 1), got {} {:?} in {:?}",
            dt.name(),
            x.shape(),
            img.domain
        ))),
    }
}

fn moved<T>(a: &Array<'_>, [c, h, w]: [usize; 3], (dy, dx): (f64, f64)) -> Result<Array<'static>>
where
    T: FftReal + Real,
    Complex<T>: PlaneElem,
{
    let mut z = a.view::<Complex<T>>()?.to_vec();
    fft2c(&mut z, (h, w, 1), Dir::Inverse, 1)?;
    fourier_shift(&mut z, (h, w), &vec![(dy as f32, dx as f32); c], 1)?;
    fft2c(&mut z, (h, w, 1), Dir::Forward, 1)?;
    Array::owned(&[c, h, w, 1], z)
}

impl Stage for RepetitionRegister {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let n = self.keys.len();
        let shifts = match s.remove(&self.shifts) {
            Ok(Entry::Meta(Meta::Floats { shape, values, .. })) if shape == [n, 2] => values,
            _ => {
                return Err(Error::Value(format!(
                    "RepetitionRegister shifts {:?} must be ({n}, 2) floats, one (dy, dx) per key",
                    self.shifts
                )));
            }
        };
        for (key, d) in self.keys.iter().zip(shifts.as_chunks::<2>().0) {
            let (dt, dims) = kspace_key(s, "RepetitionRegister", key)?;
            if d[0] == 0.0 && d[1] == 0.0 {
                continue;
            }
            let x = s.image(key)?.data();
            let out = match dt {
                DType::C64 => moved::<f32>(x, dims, (d[0], d[1]))?,
                _ => moved::<f64>(x, dims, (d[0], d[1]))?,
            };
            put(s, key, out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_rep_register.rs"]
mod tests;
