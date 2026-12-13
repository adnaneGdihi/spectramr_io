//! `CoilCombineTransform` (`data/transforms/kspace_coil_transforms.py:115`): each named k-space
//! image `(C, H, W, S)` to one combined image, through `kernels::fft::fft2c` and `coils::kspace`
//! (coil RSS, RSS back to k-space), `math::reduce::rss_threads` and `coils::combine::sense_floor_threads`.
//!
//! - `rss`: `fft2c(sqrt(sum |ifft2c(k)|^2))` as `(2, H, W, S')` [Re, Im], `S'` under the stage's
//!   `Pairing` (the owner's `fft2c` fuses adjacent slices of an even S, `S' = S / 2`).
//! - `rss_image`: `sqrt(sum |ifft2c(k)|^2)` per contiguous coil group, `(groups, H, W, S)`.
//! - `rss_per_channel`: the RSS of the real parts and of the imaginary parts as one complex
//!   image, then `fft2c`, `(2, H, W, S)`.
//! - `sense`: `fft2c(sum conj(S) x / max(sum |S|^2, floor))`, `(2, H, W, S)`: `coil_combine_sense`'s
//!   relative floor (1e-2 of each slice's peak; `coils::combine::sense_floor_threads`), elected over
//!   the owner stage's `+ 1e-8`, which amplifies noise outside the map support.
//!
//! A combined image is a new `ScalarImage` with the source's affine (the owner's
//! `subject[name] = ScalarImage(...)`). Real input: one or two channels pass through; an even
//! count is read as interleaved coil pairs only under [`RealInput::EvenChannelsArePairs`], the
//! owner's choice (F2/E10), which the caller names explicitly; an odd count is refused with the
//! owner's message. Data are complex64 (the owner's `ifft2c` casts), so complex128 is narrowed:
//! the mid-chain mount is `precision: single`. The head mount (`coil_head.rs`) is the dataset's
//! coil processing under the same row, `precision: plan` with `RealInput::OddChannelsAreMagnitudes`.
//! FFTs and sums agree with torch to float32 rounding, not bitwise.
//! Peak memory: the coil images of one key and its output.

use super::super::super::coils::combine::{SENSE_MIN_SUPPORT_FRAC, sense_floor_threads};
use super::super::super::coils::kspace::{Pairing, coil_rss, image_rss, kspace_rss};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Dir, fft2c};
use super::super::super::sample::array::Array;
use super::super::super::sample::cast::cast_complex;
use super::super::super::sample::layout::{channel_stacked_array, join_pairs, plane_after};
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;
use std::borrow::Cow;

type C32 = Complex<f32>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Rss,
    RssImage,
    RssPerChannel,
    Sense,
}

/// How a real image with an even channel count above two is read.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RealInput {
    /// Consecutive channels are (Re, Im) of one coil (the owner, `kspace_coil_transforms.py:244`).
    EvenChannelsArePairs,
    /// Refused, as an odd count is.
    Refuse,
    /// An even count is pairs and an odd count is magnitudes, RSS-combined: the dataset's rule
    /// (`torchio_subject_builder.py`), read by the head mount only (`coil_head.rs`).
    OddChannelsAreMagnitudes,
}

impl RealInput {
    /// The mid-chain mount's values, which rule `coil.real_input` serves.
    pub const NAMES: [(&str, RealInput); 2] = [
        ("even_channels_are_pairs", RealInput::EvenChannelsArePairs),
        ("refuse", RealInput::Refuse),
    ];
    /// The head mount's one value.
    pub const HEAD: (&str, RealInput) = (
        "odd_channels_are_magnitudes",
        RealInput::OddChannelsAreMagnitudes,
    );
}

pub struct CoilCombine {
    pub method: Method,
    pub keys: Vec<String>,
    pub sensitivity_key: String,
    pub groups: usize,
    pub real_input: RealInput,
    pub pairing: Pairing,
}

/// `x` as complex64 coils, or `None` when the owner passes it through.
fn coils<'a>(
    x: &'a Array<'_>,
    name: &str,
    real_input: RealInput,
) -> Result<Option<Cow<'a, [C32]>>> {
    let ch = x.shape()[0];
    let pairs = real_input == RealInput::EvenChannelsArePairs && ch.is_multiple_of(2);
    let half = || vec![C32::new(0.0, 0.0); x.len() / 2];
    Ok(Some(match x.dtype() {
        DType::C64 => Cow::Borrowed(x.view::<C32>()?),
        DType::C128 => {
            let mut z = vec![C32::new(0.0, 0.0); x.len()];
            cast_complex(x.view::<Complex<f64>>()?, &mut z)?;
            Cow::Owned(z)
        }
        _ if ch == 1 || ch == 2 => return Ok(None),
        DType::F32 if pairs => {
            let mut z = half();
            join_pairs(x.view::<f32>()?, plane_after(x.shape(), 0), &mut z, |v| v);
            Cow::Owned(z)
        }
        DType::F64 if pairs => {
            let mut z = half();
            join_pairs(x.view::<f64>()?, plane_after(x.shape(), 0), &mut z, |v| {
                v as f32
            });
            Cow::Owned(z)
        }
        _ => {
            return Err(Error::Value(format!(
                "[CoilCombine] {name} is real with {ch} channels — odd channel count is genuinely \
                 ambiguous (multi-contrast vs interleaved coils). Either (a) pass complex tensors, \
                 (b) cast to 1-channel magnitude before this transform, or (c) unmount \
                 CoilCombineTransform when coil_processing_mode != 'multi_coil'."
            )));
        }
    }))
}

impl CoilCombine {
    fn maps(&self, s: &Subject<'_>) -> Result<Option<Array<'static>>> {
        if self.method != Method::Sense || !s.contains(&self.sensitivity_key) {
            return Ok(None);
        }
        let maps = s.image(&self.sensitivity_key)?;
        let block = (maps.meta.iter())
            .any(|(k, v)| k == "complex_layout" && *v == Meta::Str("block".into()));
        if block {
            return Err(Error::Value(format!(
                "[CoilCombine] method='sense' reads '{}' in the 'block' complex layout [Re c0..cN, \
                 Im c0..cN]; SENSE accepts only the canonical 'interleaved' layout [Re c0, Im c0, \
                 Re c1, ...] (ComplexToRealTransform(interleave=True)).",
                self.sensitivity_key
            )));
        }
        Ok(Some(maps.data().clone().into_owned()))
    }

    fn sense_maps(&self, maps: Option<&Array<'_>>, c: usize) -> Result<Vec<C32>> {
        let Some(m) = maps else {
            return Err(Error::Value(format!(
                "[CoilCombine] method='sense' requires sensitivity maps but none were found under \
                 '{}' in the subject. Either supply sensitivity maps or choose \
                 method='rss'/'rss_image'. (CLAUDE.md pitfall #9)",
                self.sensitivity_key
            )));
        };
        if !m.dtype().is_complex() && m.shape()[0] != 2 * c {
            return Err(Error::Value(format!(
                "[CoilCombine] method='sense' needs complex sensitivity maps; got real maps with {} \
                 channels for {c} coils under '{}'. Provide complex ESPIRiT maps under that key, \
                 or 2*coils interleaved real channels [Re c0, Im c0, ...].",
                m.shape()[0],
                self.sensitivity_key
            )));
        }
        let maps = coils(m, &self.sensitivity_key, RealInput::EvenChannelsArePairs)?;
        Ok(maps.map(Cow::into_owned).unwrap_or_default())
    }

    fn combine(
        &self,
        k: &[C32],
        sh: &[usize],
        maps: Option<&Array<'_>>,
        t: usize,
    ) -> Result<Array<'static>> {
        let c = sh[0];
        let post = k.len() / c;
        let one = [1, sh[1], sh[2], sh[3]];
        let image = || -> Result<Vec<C32>> {
            let mut img = k.to_vec();
            fft2c(&mut img, (sh[1], sh[2], sh[3]), Dir::Inverse, t)?;
            Ok(img)
        };
        let mut out = match self.method {
            Method::Rss => {
                let (z, shape) = kspace_rss(k, [c, sh[1], sh[2], sh[3]], self.pairing, t)?;
                return channel_stacked_array(&z, &shape);
            }
            Method::RssImage => {
                if !c.is_multiple_of(self.groups) {
                    return Err(Error::Value(format!(
                        "[CoilCombine] {c} coils do not split into channel_groups={} equal groups.",
                        self.groups
                    )));
                }
                let r = image_rss(k, [c, sh[1], sh[2], sh[3]], self.groups, t)?;
                return Array::owned(&[self.groups, sh[1], sh[2], sh[3]], r);
            }
            Method::RssPerChannel => {
                let img = image()?;
                let flat: Vec<f32> = img.iter().flat_map(|z| [z.re, z.im]).collect();
                let r = coil_rss(&flat, c, 0f32, t)?;
                r.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[re, im]| C32::new(re, im))
                    .collect()
            }
            Method::Sense => {
                let m = self.sense_maps(maps, c)?;
                let img = image()?;
                if m.len() != img.len() {
                    return Err(Error::Value(format!(
                        "[CoilCombine] sense maps of {} values for coil images of {}",
                        m.len(),
                        img.len()
                    )));
                }
                let mut r = vec![C32::new(0.0, 0.0); post];
                let plane = (1, sh[1] * sh[2], sh[3]);
                let frac = SENSE_MIN_SUPPORT_FRAC;
                sense_floor_threads(&img, &m, (1, c, post), plane, frac, &mut r, t)?;
                r
            }
        };
        fft2c(&mut out, (sh[1], sh[2], sh[3]), Dir::Forward, t)?;
        channel_stacked_array(&out, &one)
    }
}

impl Stage for CoilCombine {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let maps = self.maps(s)?;
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|n| self.keys.contains(n))
            .collect();
        for name in names {
            let image = s.image(&name)?;
            let affine = *image.affine();
            let Some(z) = coils(image.data(), &name, self.real_input)? else {
                continue;
            };
            let mut sh = image.data().shape().to_vec();
            if !image.data().dtype().is_complex() {
                sh[0] /= 2;
            }
            let mut out = self.combine(&z, &sh, maps.as_ref(), ctx.threads)?;
            out.canonical_nan();
            let new = Image::held(out, affine, Kind::Scalar, Domain::Image)?;
            s.insert(name, Entry::Image(new));
        }
        Ok(())
    }
}
