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
//! back). Draws: the per-sample stream (off the counter), a uniform index per choice, or for
//! parity the owner's `[fraction]` or `[fraction, thickness]` replayed as
//! `ResolutionDegradation.indices`. Built from the shell's `_plane_options`. SIMD: the FFTs are rustfft's (run-time AVX dispatch); the window zeroing and the
//! real/complex conversions are memory-bound copies, left to the compiler. Peak memory: one complex copy of an image plus the output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::{Class, Refusal};
use super::super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::axis::centred;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, StageSpec, put};
use super::marker::maybe_int;
use super::slice_profile::{Profile, SliceProfile};
use num_complex::Complex;

pub const STAMP_KEY: &str = "resolution_degradation_record";
const OP: &str = "ResolutionDegradation";

pub struct ResolutionDegradation {
    pub fractions: Vec<f64>,
    pub thicknesses: Vec<f64>,
    pub keys: Vec<String>,
    /// The blur of each thickness (`thicknesses[i]` -> `profiles[i]`), built at construction.
    pub profiles: Vec<SliceProfile>,
    /// `run.seed`, the root of the per-sample stream.
    pub run_seed: Option<i64>,
}

impl StageSpec for ResolutionDegradation {
    const SPEC: Spec = Spec {
        name: OP,
        options: &[
            Opt::required("fractions", Ty::Any),
            Opt::required("thicknesses", Ty::Any),
            Opt::required("profile", Ty::Text),
            Opt::required("keys", Ty::Texts),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
        ],
    };

    /// One `SliceProfileTransform(decimate=False)` per thickness; the owner validates `profile`
    /// only through those, so no thickness leaves any name unrefused.
    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let thicknesses = a.numbers("thicknesses")?;
        let keys: Vec<String> = a.texts("keys")?.into_iter().map(str::to_owned).collect();
        let name = a.text("profile")?;
        let p = match thicknesses.is_empty() {
            true => Profile::SincGauss,
            false => Profile::parse(name).ok_or_else(|| {
                Refusal::owner(
                    Class::Value,
                    format!("SliceProfileTransform has no profile {name:?}"),
                )
            })?,
        };
        let profiles = thicknesses
            .iter()
            .map(|&t| SliceProfile {
                profile: p,
                thickness_mm: t,
                thickness_text: pyrepr::float(t),
                kernel_length: if p == Profile::Slr { 33 } else { 21 },
                decimate: false,
                z_axis: 3,
                keys: keys.clone(),
            })
            .collect();
        Ok(ResolutionDegradation {
            fractions: a.numbers("fractions")?,
            thicknesses,
            keys,
            profiles,
            run_seed: maybe_int(a, "run_seed")?,
        })
    }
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
    /// The fraction and thickness indices from the sample's stream (`per_sample_generator`):
    /// the same on every pass. The `file_id` check runs before any injected draw, as the owner's.
    fn draw(&self, s: &Subject<'_>, ctx: &mut StageCtx) -> Result<(usize, Option<usize>)> {
        let stream = StageCtx::per_sample_stream(s, "resolution_degradation", self.run_seed, None)?;
        if let Some(g) = ctx.replayed_as::<Vec<usize>>(OP, "indices", 0)? {
            return match (g.as_slice(), self.thicknesses.is_empty()) {
                ([f], true) => Ok((*f, None)),
                ([f, t], false) => Ok((*f, Some(*t))),
                _ => Err(Error::Value(format!(
                    "{OP}: {} replayed indices for {} thicknesses (one fraction index, then one \
                     thickness index when thicknesses are given)",
                    g.len(),
                    self.thicknesses.len()
                ))),
            };
        }
        ctx.open("resolution_degradation")?;
        let mut f = [0u64; 1];
        stream.fill_below(self.fractions.len() as u64, 0, &mut f)?;
        let t = match self.thicknesses.len() {
            0 => None,
            n => {
                let mut t = [0u64; 1];
                stream.fill_below(n as u64, 1, &mut t)?;
                Some(t[0] as usize)
            }
        };
        Ok((f[0] as usize, t))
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
                let keys: Vec<String> = s.sorted_keys().into_iter().map(pyrepr::string).collect();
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
            let mut out = match x.dtype() {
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
            out.canonical_nan(); // the FFT round trip writes x86's default NaN for inf - inf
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
