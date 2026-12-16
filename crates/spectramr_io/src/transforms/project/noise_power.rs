//! `AcquiredNoisePower`: `m4raw_repetition_triplet`'s `noise_power`, one value per complex k-space
//! key `(C, H, W, 1)` in `keys`: the acquired fraction (the share of `(H, W)` pixels whose coil sum
//! of `|k|` is non-zero, summed over coils in order in the held precision, the fraction in float32)
//! times the coil count, as the owner's `float(f) * C` rounded to float32. Served as the float32
//! stamp `into` `(len(keys),)`.
//!
//! It reads the k-space as served, so it runs before any stage that moves it: a shift fills the
//! unacquired pixels (pinned by a swap test).
//!
//! Refused at build: no key, a key named twice, a private `into`, an `into` among the keys. Raised:
//! an `into` the item already holds, a missing key, a key that is not complex k-space
//! `(C, H, W, 1)`.
//!
//! Equivalence: bitwise the family's value before M8d-2 (each pixel's sum in the same coil order).
//! Peak memory: one `H x W` sum.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::math::Real;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::concat_role::private;
use super::super::stage::{Stage, StageCtx, StageSpec};
use super::rep_register::{distinct_keys, kspace_key};
use num_complex::Complex;

pub struct AcquiredNoisePower {
    pub(crate) keys: Vec<String>,
    pub(crate) into: String,
}

impl StageSpec for AcquiredNoisePower {
    const SPEC: Spec = Spec {
        name: "AcquiredNoisePower",
        options: &[
            Opt::required("keys", Ty::Texts),
            Opt::required("into", Ty::Text),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let keys = distinct_keys(a, "AcquiredNoisePower")?;
        let into = a.text("into")?.to_owned();
        if private(&into) || keys.contains(&into) {
            return Err(Refusal::owner(
                Class::Value,
                format!(
                    "AcquiredNoisePower into {into:?} must be a public name that is not one of \
                     its keys"
                ),
            ));
        }
        Ok(AcquiredNoisePower { keys, into })
    }
}

/// The acquired fraction of `x` `(C, H, W)` times `C`, rounded to float32.
pub(crate) fn power<T: Real>(x: &[Complex<T>], c: usize, plane: usize) -> f64 {
    let mut sum = vec![T::ZERO; plane];
    for coil in x.chunks_exact(plane) {
        for (s, v) in sum.iter_mut().zip(coil) {
            *s = *s + <T as Real>::hypot(v.re, v.im);
        }
    }
    let hit = sum.iter().filter(|s| **s > T::ZERO).count();
    let acquired = hit as f32 / plane as f32;
    f64::from((f64::from(acquired) * c as f64) as f32)
}

fn of<T: Real>(s: &Subject<'_>, key: &str, [c, h, w]: [usize; 3]) -> Result<f64>
where
    Complex<T>: PlaneElem,
{
    Ok(power(s.image(key)?.data().view::<Complex<T>>()?, c, h * w))
}

impl Stage for AcquiredNoisePower {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        if s.contains(&self.into) {
            return Err(Error::Value(format!(
                "AcquiredNoisePower: the item already holds {:?}",
                self.into
            )));
        }
        let mut values = Vec::with_capacity(self.keys.len());
        for key in &self.keys {
            let (dt, dims) = kspace_key(s, "AcquiredNoisePower", key)?;
            values.push(match dt {
                DType::C64 => of::<f32>(s, key, dims)?,
                _ => of::<f64>(s, key, dims)?,
            });
        }
        let m = Meta::Floats {
            shape: vec![values.len()],
            values,
            f32: true,
        };
        s.insert(self.into.clone(), Entry::Meta(m));
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_noise_power.rs"]
mod tests;
