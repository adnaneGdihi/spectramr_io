//! `NoiseGateTransform` (`data/transforms/ulf_noise_gate.py:78`): each named image gated at its
//! noise floor, the `k`-th smallest `|x|` (`kernels::select::order::kth`, torch's `kthvalue`
//! order with NaN last), `k = clamp(int(p / 100 n), 1, n - 1)`. Values at or below the floor
//! become `mask_value`: through `x * mask` when it is 0 (so a gated negative is `-0.0` and a NaN
//! stays NaN, as the owner's product) and `where(mask, x, value)` otherwise.
//!
//! An image reaches the owner's gate `(C, H, W, S)`, so its `[2, H, W]` Re/Im branch never runs
//! and the magnitude is always `|x|`. float32 and float64 are gated in their own precision;
//! complex and float16 raise with `working`'s messages; integer images are lifted to float32
//! first, as `working` lifts them. Peak memory: one magnitude and one scratch copy.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::select::order::{Ordered, kth};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::cast_real;
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx, put_computed};

pub struct NoiseGate {
    pub keys: Vec<String>,
    pub percentile: f64,
    pub mask_value: f64,
}

fn gate<T: Real + Ordered + PlaneElem>(x: &[T], p: f64, value: f64) -> Result<Vec<T>> {
    let n = x.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let m: Vec<T> = x.iter().map(|v| v.abs()).collect();
    let k = ((p / 100.0 * n as f64) as i64).clamp(1, (n as i64 - 1).max(1)) as usize;
    let mut scratch = m.clone();
    let floor = kth(&m, k.min(n) - 1, &mut scratch)?;
    let fill = T::from_f64(value);
    Ok(x.iter()
        .zip(&m)
        .map(|(&v, &a)| {
            let keep = a > floor;
            match (value == 0.0, keep) {
                (true, true) => v * T::from_f64(1.0),
                (true, false) => v * T::ZERO,
                (false, true) => v,
                (false, false) => fill,
            }
        })
        .collect())
}

impl Stage for NoiseGate {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let names: Vec<String> = s.images(false).iter().map(|(n, _)| n.to_string()).collect();
        for key in &self.keys {
            if !names.contains(key) {
                if key == "target" {
                    continue;
                }
                return Err(Error::Key(format!(
                    "NoiseGateTransform gates '{key}', which the subject lacks."
                )));
            }
            let x = s.image(key)?.data();
            let op = format!("NoiseGateTransform[{key}]");
            let out = match x.dtype() {
                DType::F32 => Array::owned(
                    x.shape(),
                    gate(x.view::<f32>()?, self.percentile, self.mask_value)?,
                )?,
                DType::F64 => Array::owned(
                    x.shape(),
                    gate(x.view::<f64>()?, self.percentile, self.mask_value)?,
                )?,
                d if d.is_complex() => {
                    return Err(Error::Type(format!(
                        "{op} is defined on real data and got torch.{}; take the magnitude or \
                         split real and imaginary parts first",
                        d.name()
                    )));
                }
                d @ (DType::F16 | DType::BF16) => {
                    return Err(Error::Type(format!(
                        "{op} computes in float32 or float64 and got torch.{}, a held precision. \
                         A loader chain lifts held data at its entry; called on its own, lift it \
                         first.",
                        d.name()
                    )));
                }
                d => {
                    let mut f = vec![0f32; x.len()];
                    macro_rules! lift {
                        ($($dt:ident => $t:ty),*) => {
                            match d {
                                $(DType::$dt => cast_real(x.view::<$t>()?, &mut f)?,)*
                                _ => {
                                    return Err(Error::Type(format!(
                                        "{op} on the plane gates real images, not torch.{}",
                                        d.name()
                                    )));
                                }
                            }
                        };
                    }
                    lift!(U8 => u8, I8 => i8, I16 => i16, U16 => u16,
                          I32 => i32, U32 => u32, I64 => i64, U64 => u64);
                    Array::owned(x.shape(), gate(&f, self.percentile, self.mask_value)?)?
                }
            };
            put_computed(s, key, out)?;
        }
        Ok(())
    }
}
