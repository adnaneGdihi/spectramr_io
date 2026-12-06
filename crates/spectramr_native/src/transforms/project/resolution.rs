//! `ResolutionDegradation` (`data/transforms/resolution_degradation.py:49`): per sample one
//! fraction `f` (and, when thicknesses are given, one slice thickness) is drawn; each key's image
//! `(C, W, H, D)` is low-passed in-plane by `ifft2c(zero_pad(crop(fft2c(x))))` to the centred
//! `(max(1, round(W f)), max(1, round(H f)))` window, the real part kept for a real image, then the
//! thickness's `SliceProfileTransform(decimate=False)` blurs the keys (the `SliceProfile` stage),
//! and `resolution_degradation_record` is stamped. Crop then pad at the same centred offsets
//! (`resolution_adjoint._offsets`, `masks::rules::centred`) is the spectrum with every bin
//! outside the window zeroed, which is what is computed here (`kernels::fft::fft2c` in place).
//!
//! Equivalence: the FFTs agree with torch's to rounding (2e-6 float32, 1e-12 float64, as
//! `KSpaceTruncation`); a full window returns the data unchanged (bitwise); the slice profile at
//! its own level; stamp, history, errors and messages as the owner's. float32, float64 and complex
//! images; integer and half images refused by name (the owner low-passes in complex64 and casts
//! back). Draws: the owner's indices (`given`, parity) else the stage stream, a uniform index per
//! choice. SIMD: the FFTs are rustfft's (run-time AVX dispatch); the window zeroing and the
//! real/complex conversions are memory-bound copies, left to the compiler. Peak memory: one complex copy of an image plus the output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::masks::rules::centred;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, put};
use super::slice_profile::SliceProfile;
use num_complex::Complex;

pub const STAMP_KEY: &str = "resolution_degradation_record";
const OP: &str = "ResolutionDegradation";

pub struct ResolutionDegradation {
    pub fractions: Vec<f64>,
    pub thicknesses: Vec<f64>,
    pub keys: Vec<String>,
    /// The blur of each thickness (`thicknesses[i]` -> `profiles[i]`), built at construction.
    pub profiles: Vec<SliceProfile>,
    /// The owner's drawn indices `(fraction, thickness)` (parity).
    pub given: Option<(usize, Option<usize>)>,
}

/// The centred window of `x` `(C, H, W, D)` kept in k-space, the rest zeroed, back in image space.
fn lowpass<T: Real + FftReal>(
    z: &mut [Complex<T>],
    sh: &[usize],
    (kh, kw): (usize, usize),
    t: usize,
) -> Result<()> {
    let (h, w, d) = (sh[1], sh[2], sh[3]);
    fft2c(z, (h, w, d), Dir::Forward, t)?;
    let (rows, cols) = (centred(h, kh), centred(w, kw));
    for plane in z.chunks_exact_mut((h * w * d).max(1)) {
        for (r, row) in plane.chunks_exact_mut((w * d).max(1)).enumerate() {
            for (c, px) in row.chunks_exact_mut(d.max(1)).enumerate() {
                if !rows.contains(&r) || !cols.contains(&c) {
                    px.fill(Complex::new(T::ZERO, T::ZERO));
                }
            }
        }
    }
    fft2c(z, (h, w, d), Dir::Inverse, t)
}

fn lowpassed<T: Real + FftReal + PlaneElem>(
    x: &Array<'_>,
    size: (usize, usize),
    t: usize,
) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    let sh = x.shape().to_vec();
    if x.dtype().is_complex() {
        let mut z = x.view::<Complex<T>>()?.to_vec();
        lowpass(&mut z, &sh, size, t)?;
        return Array::owned(&sh, z);
    }
    let mut z: Vec<Complex<T>> = x
        .view::<T>()?
        .iter()
        .map(|&v| Complex::new(v, T::ZERO))
        .collect();
    lowpass(&mut z, &sh, size, t)?;
    Array::owned(&sh, z.into_iter().map(|z| z.re).collect::<Vec<T>>())
}

impl ResolutionDegradation {
    fn draw(&self, s: &Subject<'_>, ctx: &mut StageCtx) -> Result<(usize, Option<usize>)> {
        let missing = match s.get("file_id") {
            None | Some(Entry::Meta(Meta::None)) => true,
            Some(Entry::Meta(Meta::Str(v))) => v.is_empty(),
            Some(_) => false,
        };
        if missing {
            let mut keys: Vec<String> = s.keys().map(pyrepr::string).collect();
            keys.sort();
            return Err(Error::Value(format!(
                "resolution_degradation draws its randomness per sample from `file_id` so that \
                 validation is repeatable, and this subject carries none (keys: [{}]). The \
                 dataset must set subject['file_id'].",
                keys.join(", ")
            )));
        }
        if let Some(g) = self.given {
            return Ok(g);
        }
        let f = ctx.below(OP, self.fractions.len() as u64, 1)?[0] as usize;
        let t = match self.thicknesses.len() {
            0 => None,
            n => Some(ctx.below(OP, n as u64, 1)?[0] as usize),
        };
        Ok((f, t))
    }
}

impl Stage for ResolutionDegradation {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let (fi, ti) = self.draw(s, ctx)?;
        let f = *self
            .fractions
            .get(fi)
            .ok_or_else(|| Error::Value(format!("no fraction {fi}")))?;
        for key in &self.keys {
            if !s.contains(key) {
                let mut keys: Vec<String> = s.keys().map(pyrepr::string).collect();
                keys.sort();
                return Err(Error::Value(format!(
                    "resolution_degradation: subject has no {}; it has [{}].",
                    pyrepr::string(key),
                    keys.join(", ")
                )));
            }
            let x = s.image(key)?.data();
            let (h, w) = (x.shape()[1], x.shape()[2]);
            let side = |n: usize| ((n as f64 * f).round_ties_even() as usize).max(1);
            let size = (side(h), side(w));
            if size == (h, w) {
                continue;
            }
            if size.0 > h || size.1 > w {
                return Err(Error::Value(format!(
                    "cannot keep a ({}, {}) block of a ({h}, {w}) k-space.",
                    size.0, size.1
                )));
            }
            let out = match x.dtype() {
                DType::F32 | DType::C64 => lowpassed::<f32>(x, size, ctx.threads)?,
                DType::F64 | DType::C128 => lowpassed::<f64>(x, size, ctx.threads)?,
                d => {
                    return Err(Error::Type(format!(
                        "{OP} on the plane low-passes float32, float64 or complex images, not \
                         torch.{} ({})",
                        d.name(),
                        pyrepr::string(key)
                    )));
                }
            };
            put(s, key, out)?;
        }
        let thickness = match ti {
            Some(i) => {
                let p = self
                    .profiles
                    .get(i)
                    .ok_or_else(|| Error::Value(format!("no thickness {i}")))?;
                p.apply(s, ctx)?;
                // The owner calls its `SliceProfileTransform`, which records itself first.
                s.add_stage("SliceProfileTransform", Vec::new());
                pyrepr::float(self.thicknesses[i])
            }
            None => "None".into(),
        };
        let stamp = format!(
            "fraction={};slice_thickness_mm={thickness}",
            pyrepr::general(f, 6)
        );
        s.insert(STAMP_KEY.into(), Entry::Meta(Meta::Str(stamp)));
        Ok(())
    }
}
