//! `PhaseResidualTransform` (`data/transforms/phase_residual.py:48`): the background-removed phase
//! of each key's complex measurement, `r = wrap(angle z - angle LowPass(u))` with `u = z / |z|` the
//! unit phasor (`1` where `z = 0`) and `LowPass` a `k x k` box over the `(X, Y)` plane of each
//! channel and depth slice, zero padded by `k / 2` (`avg_pool2d`, `count_include_pad`; the common
//! divisor `k^2` cancels in the angle and is not applied). `wrap` maps into `(-pi, pi]`. Written
//! as a copy of the image (affine kept) named `output_key`, or `<output_key>_<key>` with several
//! keys, in the image's real dtype.
//!
//! The complex value is the owner's `_to_complex`: complex as is, an even real channel count as
//! `complex(x[:C/2], x[C/2:])`, an odd one as `complex(x, 0)`. Integer images raise
//! `torch.complex`'s error, as the owner's; keys not in the subject and images under 3-D are
//! skipped.
//!
//! Deliberate divergence from the Python owner: its `avg_pool2d(unit.real.unsqueeze(0), ...)`
//! sees a 5-D tensor for every 4-D image and raises, so it never produces a residual. This is the
//! per-`(X, Y)`-plane low-pass it intended (owner ruling 2026-12-11: owner defects are fixed in
//! Rust only). The phasor, the box sums and the wrap are float64 IEEE operations in a fixed order
//! (the window's x offset outer, y inner) with no contraction, so `backend::cuda` reproduces them
//! bit for bit; only `atan2` is the platform's (float64, rounded once to the output). No draws.
//! Peak memory: the float64 phasor `2 C X Y Z`, the phase `C X Y Z` and the output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use super::intensity_aug::torch_int_name;

pub struct PhaseResidual {
    /// The owner's `kernel_size` (positive and odd, checked at construction).
    pub kernel_size: usize,
    pub keys: Vec<String>,
    pub output_key: String,
}

/// The complex measurement `(re, im)` of an image as float64 planes, and its real dtype.
fn complex_of(x: &Array<'_>, key: &str) -> Result<(Vec<f64>, Vec<f64>, usize, DType)> {
    let c = x.shape()[0];
    let n = x.len() / c.max(1);
    let (re, im, cc, dt) = match x.dtype() {
        DType::C64 => {
            let v = x.view::<num_complex::Complex<f32>>()?;
            (
                v.iter().map(|z| f64::from(z.re)).collect(),
                v.iter().map(|z| f64::from(z.im)).collect(),
                c,
                DType::F32,
            )
        }
        DType::C128 => {
            let v = x.view::<num_complex::Complex<f64>>()?;
            (
                v.iter().map(|z| z.re).collect(),
                v.iter().map(|z| z.im).collect(),
                c,
                DType::F64,
            )
        }
        d @ (DType::F32 | DType::F64) => {
            let v: Vec<f64> = match d {
                DType::F32 => x.view::<f32>()?.iter().map(|&v| f64::from(v)).collect(),
                _ => x.view::<f64>()?.to_vec(),
            };
            if c.is_multiple_of(2) {
                let h = c / 2 * n;
                (v[..h].to_vec(), v[h..].to_vec(), c / 2, d)
            } else {
                let z = vec![0.0; v.len()];
                (v, z, c, d)
            }
        }
        d => {
            return Err(match torch_int_name(d) {
                Some(n) => Error::Runtime(format!(
                    "Expected both inputs to be Half, Float or Double tensors but got {n} and {n}"
                )),
                None => Error::Type(format!(
                    "PhaseResidualTransform on the plane reads float32, float64, complex64, \
                     complex128 or integer images, not torch.{} ({key:?})",
                    d.name()
                )),
            });
        }
    };
    Ok((re, im, cc, dt))
}

/// The unit phasor of `(re, im)`: `z / |z|`, `(1, 0)` at zero, NaN propagated.
pub fn phasor(re: f64, im: f64) -> (f64, f64) {
    let m = (re * re + im * im).sqrt();
    if m == 0.0 {
        (1.0, 0.0)
    } else {
        (re / m, im / m)
    }
}

/// `a - b` of two angles in `[-pi, pi]` wrapped into `(-pi, pi]`.
pub fn wrapped(a: f64, b: f64) -> f64 {
    let d = a - b;
    let two_pi = 2.0 * std::f64::consts::PI;
    if d > std::f64::consts::PI {
        d - two_pi
    } else if d <= -std::f64::consts::PI {
        d + two_pi
    } else {
        d
    }
}

/// The residual of `(re, im)` over planes `(cc, nx, ny, nz)`, kernel `k`.
fn residual(re: &[f64], im: &[f64], [cc, nx, ny, nz]: [usize; 4], k: usize) -> Vec<f64> {
    let u: Vec<(f64, f64)> = re.iter().zip(im).map(|(&a, &b)| phasor(a, b)).collect();
    let p = (k / 2) as i64;
    let mut out = vec![0.0; re.len()];
    for c in 0..cc {
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let (mut sr, mut si) = (0.0f64, 0.0f64);
                    for dx in -p..=p {
                        let xx = x as i64 + dx;
                        if xx < 0 || xx >= nx as i64 {
                            continue;
                        }
                        for dy in -p..=p {
                            let yy = y as i64 + dy;
                            if yy < 0 || yy >= ny as i64 {
                                continue;
                            }
                            let j = ((c * nx + xx as usize) * ny + yy as usize) * nz + z;
                            sr += u[j].0;
                            si += u[j].1;
                        }
                    }
                    let i = ((c * nx + x) * ny + y) * nz + z;
                    out[i] = wrapped(im[i].atan2(re[i]), si.atan2(sr));
                }
            }
        }
    }
    out
}

impl Stage for PhaseResidual {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for key in &self.keys {
            if !s.contains(key) {
                continue;
            }
            let img = s.image(key)?;
            let sh = img.data().shape().to_vec();
            if sh.len() < 3 {
                continue;
            }
            if sh.len() != 4 {
                return Err(Error::Value(format!(
                    "PhaseResidualTransform on the plane reads (C, X, Y, Z) images; {key:?} has \
                     shape {sh:?}"
                )));
            }
            let (re, im, cc, dt) = complex_of(img.data(), key)?;
            let r = residual(&re, &im, [cc, sh[1], sh[2], sh[3]], self.kernel_size);
            let shape = [cc, sh[1], sh[2], sh[3]];
            let data = match dt {
                DType::F32 => {
                    Array::owned(&shape, r.iter().map(|&v| v as f32).collect::<Vec<_>>())?
                }
                _ => Array::owned(&shape, r)?,
            };
            let mut copy = img.clone();
            let mut data = data;
            data.canonical_nan();
            copy.replace_data(data)?;
            let name = if self.keys.len() == 1 {
                self.output_key.clone()
            } else {
                format!("{}_{key}", self.output_key)
            };
            s.insert(name, Entry::Image(copy));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_phase_has_no_residual_and_the_wrap_is_half_open() {
        let re = vec![0.0, 1.0, -2.0, 0.5];
        let im = vec![1.0, 1.0, 2.0, 0.5];
        let k = residual(&re, &im, [1, 2, 2, 1], 1);
        assert!(k.iter().all(|v| *v == 0.0));
        assert_eq!(wrapped(std::f64::consts::PI, -std::f64::consts::PI), 0.0);
        assert!(wrapped(3.0, -3.0) < 0.0);
        assert_eq!(phasor(0.0, 0.0), (1.0, 0.0));
    }
}
