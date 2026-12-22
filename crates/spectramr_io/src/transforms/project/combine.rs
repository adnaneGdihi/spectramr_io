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
//! Keys reading one buffer are combined once, each with its own copy of the result.
//! Peak memory: the outputs, plus one coil image on one thread for the RSS (else all of a key's).

use super::super::super::coils::combine::{SENSE_MIN_SUPPORT_FRAC, sense_floor_threads};
use super::super::super::coils::kspace::{
    Pairing, coil_rss, image_rss, image_rss_pairs, rss_to_kspace,
};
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

/// The coils of an image: complex64, or the (Re, Im) channel pairs still as stored, which the RSS
/// joins one coil at a time.
enum Coils<'a> {
    Complex(Cow<'a, [C32]>),
    Pairs32(&'a [f32]),
    Pairs64(&'a [f64]),
}

fn joined<S: Copy>(x: &[S], plane: usize, f: impl Fn(S) -> f32) -> Vec<C32> {
    let mut z = vec![C32::new(0.0, 0.0); x.len() / 2];
    join_pairs(x, plane, &mut z, f);
    z
}

impl<'a> Coils<'a> {
    /// Every coil as complex64; `plane` is one coil's length.
    fn complex(self, plane: usize) -> Cow<'a, [C32]> {
        match self {
            Coils::Complex(z) => z,
            Coils::Pairs32(x) => Cow::Owned(joined(x, plane, |v| v)),
            Coils::Pairs64(x) => Cow::Owned(joined(x, plane, |v| v as f32)),
        }
    }

    /// `sqrt(sum |ifft2c(k)|^2)` per coil group.
    fn image_rss(&self, sh: [usize; 4], groups: usize, t: usize) -> Result<Vec<f32>> {
        match self {
            Coils::Complex(z) => image_rss(z, sh, groups, t),
            Coils::Pairs32(x) => image_rss_pairs(x, sh, groups, t, |v| v),
            Coils::Pairs64(x) => image_rss_pairs(x, sh, groups, t, |v| v as f32),
        }
    }
}

/// `x` as complex64 coils, or `None` when the owner passes it through.
fn coils<'a>(x: &'a Array<'_>, name: &str, real_input: RealInput) -> Result<Option<Coils<'a>>> {
    let ch = x.shape()[0];
    let pairs = real_input == RealInput::EvenChannelsArePairs && ch.is_multiple_of(2);
    Ok(Some(match x.dtype() {
        DType::C64 => Coils::Complex(Cow::Borrowed(x.view::<C32>()?)),
        DType::C128 => {
            let mut z = vec![C32::new(0.0, 0.0); x.len()];
            cast_complex(x.view::<Complex<f64>>()?, &mut z)?;
            Coils::Complex(Cow::Owned(z))
        }
        _ if ch == 1 || ch == 2 => return Ok(None),
        DType::F32 if pairs => Coils::Pairs32(x.view::<f32>()?),
        DType::F64 if pairs => Coils::Pairs64(x.view::<f64>()?),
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
        let plane = plane_after(m.shape(), 0);
        Ok(maps.map_or_else(Vec::new, |z| z.complex(plane).into_owned()))
    }

    fn combine(
        &self,
        k: Coils<'_>,
        sh: [usize; 4],
        maps: Option<&Array<'_>>,
        t: usize,
    ) -> Result<Array<'static>> {
        let c = sh[0];
        let post = plane_after(&sh, 0);
        let one = [1, sh[1], sh[2], sh[3]];
        let image = |k: Coils<'_>| -> Result<Vec<C32>> {
            let mut img = k.complex(post).into_owned();
            fft2c(&mut img, (sh[1], sh[2], sh[3]), Dir::Inverse, t)?;
            Ok(img)
        };
        let mut out = match self.method {
            Method::Rss => {
                let (z, shape) = rss_to_kspace(k.image_rss(sh, 1, t)?, sh, self.pairing, t)?;
                return channel_stacked_array(&z, &shape);
            }
            Method::RssImage => {
                if !c.is_multiple_of(self.groups) {
                    return Err(Error::Value(format!(
                        "[CoilCombine] {c} coils do not split into channel_groups={} equal groups.",
                        self.groups
                    )));
                }
                let r = k.image_rss(sh, self.groups, t)?;
                return Array::owned(&[self.groups, sh[1], sh[2], sh[3]], r);
            }
            Method::RssPerChannel => {
                let img = image(k)?;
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
                let img = image(k)?;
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

/// Per name, the first of `names` whose image reads the same buffer (itself when none is earlier).
pub(super) fn first_reading(s: &Subject<'_>, names: &[String]) -> Result<Vec<usize>> {
    let reads = |n: &String| -> Result<_> {
        let d = s.image(n)?.data();
        Ok((d.bytes().as_ptr(), d.dtype(), d.shape().to_vec()))
    };
    let at = names.iter().map(reads).collect::<Result<Vec<_>>>()?;
    Ok((at.iter())
        .map(|a| at.iter().position(|b| a == b).unwrap_or(0))
        .collect())
}

impl Stage for CoilCombine {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let maps = self.maps(s)?;
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|n| self.keys.contains(n))
            .collect();
        let first = first_reading(s, &names)?;
        for (at, name) in names.iter().enumerate() {
            let image = s.image(name)?;
            let affine = *image.affine();
            let Some(z) = coils(image.data(), name, self.real_input)? else {
                continue;
            };
            // The keys of a dataset link read one buffer: combined once, each key its own copy.
            let out = if first[at] < at {
                s.image(&names[first[at]])?.data().clone().into_owned()
            } else {
                let mut sh = image.shape();
                if !image.data().dtype().is_complex() {
                    sh[0] /= 2;
                }
                let mut out = self.combine(z, sh, maps.as_ref(), ctx.threads)?;
                out.canonical_nan();
                out
            };
            let new = Image::held(out, affine, Kind::Scalar, Domain::Image)?;
            s.insert(name.clone(), Entry::Image(new));
        }
        Ok(())
    }
}
