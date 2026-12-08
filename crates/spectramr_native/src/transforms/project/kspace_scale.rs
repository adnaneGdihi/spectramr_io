//! `KSpaceNormalizationSpec.compute_scale` (`data/transforms/normalization.py:1026`) on one
//! subject image `(C, H, W, S)`, `channel_dim = 0`, by `scale_domain`:
//!
//! - `kspace` (`_kspace_patch_scale`, `:547`): the float32 quantile of `compute_magnitude`, over
//!   the centred `int(n cf)` patch of magnitude axes 1 and 2 when `log_scaling` and a
//!   `center_fraction` are set (`kernels::norm::stats::crop2`, `quantile_scale`).
//! - `image`, `acs`, `acs_window` (`kspace_image_domain_scale`, `:379`): `kernels::norm::scale::
//!   image_scale` of the k-space moved to `(C, S, H, W)`, all of it, the `acs_band_rows` band
//!   (`masks::rules::AcsRule::RoundOnDc`) along the phase-encode axis, or the `acs_window` box.
//!
//! One owner behaviour is named, never fixed: [`PatchDims::OwnerMagnitudeShape`]. The patch is
//! cut on axes 1 and 2 of the *magnitude*, whose shape `compute_magnitude` changes for real
//! interleaved input (`(C/2, 1, H, W, S)`): the cut then spans the size-1 axis and `H`, with
//! `H`'s width taken from `H`, and leaves `W` whole. [`PatchDims::Spatial`] cuts `H` and `W`.
//! Real data is read in its precision and the quantile is float32, as the owner's `.float()`.
//! complex128 in the image domains is refused (a plane choice: the scale kernel is complex64).
//! Peak memory: the magnitude (and its patch), or a complex64 copy of the k-space (two when `S`
//! is above 1: the owner's axis move) plus the masked copy and RSS of `image_scale`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elementwise::magnitude_threads;
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::kernels::norm::scale::{Keep, image_scale, patch_scale};
use super::super::super::masks::rules::{AcsRule, acs_lines, acs_window};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::cast::pairs_to_complex64;
use super::super::super::sample::layout::PeAxis;
use super::normalize::{Magnitude, into_f32, real_magnitude};
use num_complex::{Complex, Complex32};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Kspace,
    Image,
    /// The band runs along `H` (`phase_encode_axis = -2`) or `W` (`-1`).
    Acs {
        rows: bool,
    },
    AcsWindow,
}

impl Domain {
    /// The `scale_domain` named `name`; `acs` runs along `H` when `phase_encode_axis` is -2 and
    /// refuses an undeclared (`None`) or other axis, as `KSpaceNormalizationSpec` does.
    pub fn parse(name: &str, phase_encode_axis: Option<i64>) -> Result<Domain> {
        Ok(match name {
            "kspace" => Domain::Kspace,
            "image" => Domain::Image,
            "acs" => Domain::Acs {
                rows: match phase_encode_axis {
                    Some(v) => PeAxis::from_int(v)? == PeAxis::W,
                    None => {
                        return Err(Error::Value(
                            "scale_domain='acs' needs phase_encode_axis (-1 or -2), got None"
                                .to_string(),
                        ));
                    }
                },
            },
            "acs_window" => Domain::AcsWindow,
            other => {
                return Err(Error::Value(format!(
                    "unknown scale domain {other:?}; one of kspace, image, acs, acs_window"
                )));
            }
        })
    }

    /// The k-space an image-domain scale keeps on an `(h, w)` plane at centre fraction `cf`.
    pub fn keep(self, h: usize, w: usize, cf: f64) -> Keep {
        match self {
            Domain::Acs { rows: true } => {
                Keep::Rows(acs_lines(h, cf, AcsRule::RoundOnDc { min: 1 }))
            }
            Domain::Acs { rows: false } => {
                Keep::Cols(acs_lines(w, cf, AcsRule::RoundOnDc { min: 1 }))
            }
            Domain::AcsWindow => {
                let (r, k) = acs_window(h, w, cf);
                Keep::Window(r, k)
            }
            Domain::Image | Domain::Kspace => Keep::All,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PatchDims {
    OwnerMagnitudeShape,
    Spatial,
}

impl PatchDims {
    pub const NAMES: [(&str, PatchDims); 2] = [
        ("owner_magnitude_shape", PatchDims::OwnerMagnitudeShape),
        ("spatial", PatchDims::Spatial),
    ];
}

#[derive(Clone, Copy)]
pub struct ScaleSpec {
    pub percentile: f64,
    pub eps: f64,
    pub log_scaling: bool,
    pub center_fraction: Option<f64>,
    pub domain: Domain,
    pub patch: PatchDims,
}

/// The shape of `compute_magnitude(x)` for a real `x` of `shape` (`normalization.py:164-194`).
fn owner_magnitude_shape(shape: &[usize]) -> Vec<usize> {
    let tail = |from: usize| shape[from..].to_vec();
    match shape {
        [c, 2, ..] if shape.len() >= 3 => [vec![*c, 1], tail(2)].concat(),
        [2, ..] => [vec![1], tail(1)].concat(),
        [c, ..] if shape.len() >= 3 && c.is_multiple_of(2) && *c > 0 => {
            [vec![c / 2, 1], tail(1)].concat()
        }
        _ => shape.to_vec(),
    }
}

fn real_mag<T: Real + PlaneElem>(x: &Array<'_>, eps: f64, t: usize) -> Result<Vec<f32>> {
    let m = real_magnitude(x.view::<T>()?, x.shape(), eps, Magnitude::OwnerLayouts, t)?;
    Ok(into_f32(m))
}

fn complex_mag<T: Real>(x: &Array<'_>, t: usize) -> Result<Vec<f32>>
where
    Complex<T>: PlaneElem,
{
    let mut m = vec![T::ZERO; x.len()];
    magnitude_threads(x.view::<Complex<T>>()?, &mut m, t)?;
    Ok(into_f32(m))
}

impl ScaleSpec {
    fn patch_scale(&self, x: &Array<'_>, t: usize) -> Result<f32> {
        let sh = x.shape();
        let (m, owner_shape) = match x.dtype() {
            DType::C64 => (complex_mag::<f32>(x, t)?, sh.to_vec()),
            DType::C128 => (complex_mag::<f64>(x, t)?, sh.to_vec()),
            DType::F32 => (real_mag::<f32>(x, self.eps, t)?, owner_magnitude_shape(sh)),
            DType::F64 => (real_mag::<f64>(x, self.eps, t)?, owner_magnitude_shape(sh)),
            d => return Err(unsupported(d)),
        };
        let ms = match self.patch {
            PatchDims::OwnerMagnitudeShape => owner_shape,
            PatchDims::Spatial => {
                let plane: usize = sh[1..].iter().product();
                [vec![m.len() / plane.max(1)], sh[1..].to_vec()].concat()
            }
        };
        let (cf, log) = (self.center_fraction, self.log_scaling);
        patch_scale(m, &ms, 1, cf, log, self.percentile, self.eps, t)
    }

    fn image_domain_scale(&self, x: &Array<'_>, t: usize) -> Result<f32> {
        let sh = x.shape();
        let k: Vec<Complex32> = match x.dtype() {
            DType::C64 => x.view::<Complex32>()?.to_vec(),
            DType::F32 | DType::F64 if !sh[0].is_multiple_of(2) => {
                return Err(Error::Value(format!(
                    "[kspace_image_domain_scale] a real k-space tensor must be Re/Im interleaved \
                     along channel_dim=0, and this one has {} channels. Serve it complex or \
                     interleaved, or declare data.processing.kspace_scale_domain: kspace.",
                    sh[0]
                )));
            }
            DType::F32 => pairs_to_complex64(x.view::<f32>()?, sh),
            DType::F64 => pairs_to_complex64(x.view::<f64>()?, sh),
            d => return Err(unsupported(d)),
        };
        let c = if x.dtype().is_complex() {
            sh[0]
        } else {
            sh[0] / 2
        };
        let (h, w, s) = (sh[1], sh[2], sh[3]);
        // The owner's quantile reads `(C, S, H, W)` order, which decimates by stride past 2^24.
        let moved = if s == 1 {
            k
        } else {
            let mut m = vec![Complex32::default(); k.len()];
            permute_threads(&k, &[c, h, w, s], &[0, 3, 1, 2], &mut m, t)?;
            m
        };
        // The spec refuses acs and acs_window without a fraction; the band reads it only there.
        let keep = self.domain.keep(h, w, self.center_fraction.unwrap_or(0.0));
        image_scale(&moved, c, s, h, w, &keep, self.percentile, self.eps, t)
    }

    /// The scale of `x` `(C, H, W, S)`, as `compute_scale(x, channel_dim=0, ...)`.
    pub fn of(&self, x: &Array<'_>, t: usize) -> Result<f32> {
        if x.shape().len() != 4 {
            return Err(Error::Value(format!(
                "the k-space scale reads (C, H, W, S) images, not {:?}",
                x.shape()
            )));
        }
        match self.domain {
            Domain::Kspace => self.patch_scale(x, t),
            _ => self.image_domain_scale(x, t),
        }
    }
}

fn unsupported(d: DType) -> Error {
    Error::Type(format!(
        "k-space normalization on the plane reads float32, float64, complex64 (and complex128 \
         in the kspace domain), not {}",
        d.name()
    ))
}
