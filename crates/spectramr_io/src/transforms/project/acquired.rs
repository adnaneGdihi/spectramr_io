//! `AcquiredMeasurement` (`data/transforms/acquired_measurement.py:51`): the file's own k-space
//! ([`acquired_source`]; none raises) is the measurement. `input` and an independent
//! copy `measured_kspace` are that k-space, and `mask` is the float32 label `(1, n1, n2, D)` of its
//! acquired phase-encode lines per slice (`acquired_pe_support`, `support_volume`).
//!
//! A line is acquired when the sum of `|z|` over coils and the other in-plane axis is `> 0`
//! (`core/acquired_lines.py:21`), so one NaN in it makes it unacquired. `|z|` is torch's
//! vectorised `sqrt(re^2 + im^2)` in the data's precision, so a coefficient whose square
//! underflows counts as zero. A real input is Re/Im-interleaved coils (an odd count raises). The
//! owner's two guards are kept: a slice with no line, and a fully sampled phase-encode axis
//! beside an empty readout line (a swapped declared axis). Peak memory: the two copies `input` and
//! `measured_kspace`, a complex copy of a Re/Im-interleaved real k-space, and the mask.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::layout::{join_pairs, plane_after};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
use super::acquired_source::acquired_source;
use num_complex::Complex;
use std::borrow::Cow;

pub struct AcquiredMeasurement {
    /// `phase_encode_axis == -1`: lines index axis 2; `-2`: axis 1.
    pub pe_last: bool,
}

/// The k-space as complex values: a complex array as is, a real one joined from its
/// Re/Im-interleaved coils.
fn pairs<'x, T: Real + PlaneElem>(x: &'x Array<'_>) -> Result<Cow<'x, [Complex<T>]>>
where
    Complex<T>: PlaneElem,
{
    let sh = x.shape();
    if x.dtype().is_complex() {
        return Ok(Cow::Borrowed(x.view::<Complex<T>>()?));
    }
    if !sh[0].is_multiple_of(2) {
        return Err(Error::Value(format!(
            "An acquired measurement needs multi-coil k-space; {} real channels is an odd \
             count, a combined image.",
            sh[0]
        )));
    }
    let mut z = vec![Complex::new(T::ZERO, T::ZERO); x.len() / 2];
    join_pairs(x.view::<T>()?, plane_after(sh, 0), &mut z, |v| v);
    Ok(Cow::Owned(z))
}

/// `acquired_lines` per slice `d` along axis 2 (`last`) or 1: `(D, n)` row-major.
pub fn lines<T: Real>(z: &[Complex<T>], dims: [usize; 3], last: bool) -> Vec<bool> {
    let [n1, n2, d] = dims;
    let n = if last { n2 } else { n1 };
    lines_by(z, d * n, |k| {
        let (i, j, s) = ((k / (n2 * d)) % n1, (k / d) % n2, k % d);
        s * n + if last { j } else { i }
    })
}

/// [`lines`] of a `(D, C, n1, n2)` volume read in place (no `(C, n1, n2, D)` copy).
pub fn lines_slice_major<T: Real>(z: &[Complex<T>], dims: [usize; 4], last: bool) -> Vec<bool> {
    let [d, _, n1, n2] = dims;
    let n = if last { n2 } else { n1 };
    let per_slice = z.len() / d.max(1);
    lines_by(z, d * n, |k| {
        let (s, i, j) = (k / per_slice, (k / n2) % n1, k % n2);
        s * n + if last { j } else { i }
    })
}

/// `acquired_lines` of one item with Re/Im-interleaved coils `(2C, n1, n2, D)`, summed over coils
/// and slices as the owner does: `(n,)` along axis 1 (`rows`) or 2.
pub fn item_lines<T: Real>(v: &[T], sh: [usize; 4], rows: bool) -> Vec<bool> {
    let [c, n1, n2, d] = sh;
    let mut acc = vec![(false, false); if rows { n1 } else { n2 }];
    let block = n1 * n2 * d;
    for coil in 0..c / 2 {
        let (re, im) = v[2 * coil * block..][..2 * block].split_at(block);
        for q in 0..n1 * n2 {
            let a = &mut acc[if rows { q / n2 } else { q % n2 }];
            for k in q * d..(q + 1) * d {
                let m = re[k] * re[k] + im[k] * im[k];
                a.0 |= m.is_nan();
                a.1 |= m > T::ZERO;
            }
        }
    }
    acc.into_iter().map(|(nan, nz)| nz && !nan).collect()
}

/// Per `(slice, line)` slot of `at(k)`: acquired when a value is non-zero and none is NaN.
fn lines_by<T: Real>(z: &[Complex<T>], slots: usize, at: impl Fn(usize) -> usize) -> Vec<bool> {
    let mut acc = vec![(false, false); slots];
    for (k, v) in z.iter().enumerate() {
        let m = v.re * v.re + v.im * v.im;
        let a = &mut acc[at(k)];
        a.0 |= m.is_nan();
        a.1 |= m > T::ZERO;
    }
    acc.into_iter().map(|(nan, nz)| nz && !nan).collect()
}

/// `support_volume`: the `(D, n)` lines as the `(n1, n2, D)` plane, `on` where acquired.
pub fn support_plane<V: Copy>(
    support: &[bool],
    dims: [usize; 3],
    last: bool,
    on: V,
    off: V,
) -> Vec<V> {
    let [n1, n2, d] = dims;
    let n = if last { n2 } else { n1 };
    (0..n1 * n2 * d)
        .map(|k| {
            let (i, j, z) = (k / (n2 * d), (k / d) % n2, k % d);
            if support[z * n + if last { j } else { i }] {
                on
            } else {
                off
            }
        })
        .collect()
}

/// The k-space key the measurement is read from, by the keys the item holds.
pub(crate) fn source_key(has: impl Fn(&str) -> bool) -> Result<&'static str> {
    let source = acquired_source("AcquiredMeasurement", has)?.ok_or_else(|| {
        Error::Value(
            "An acquired measurement reads the file's k-space, and the subject carries none."
                .into(),
        )
    })?;
    Ok(source.key)
}

pub(super) fn file_id(s: &Subject<'_>) -> String {
    match s.get("file_id") {
        None => "?".into(),
        Some(e) => pyrepr::scalar_str(e).unwrap_or_else(|| "<file_id not a scalar>".into()),
    }
}

impl AcquiredMeasurement {
    fn support<T: Real + PlaneElem>(
        &self,
        x: &Array<'_>,
        id: &dyn Fn() -> String,
    ) -> Result<Vec<bool>>
    where
        Complex<T>: PlaneElem,
    {
        let sh = x.shape();
        let dims = [sh[1], sh[2], sh[3]];
        let z = pairs::<T>(x)?;
        let support = lines(&z, dims, self.pe_last);
        let n = if self.pe_last { sh[2] } else { sh[1] };
        if support
            .chunks_exact(n.max(1))
            .any(|slice| !slice.iter().any(|&v| v))
            || n == 0
        {
            return Err(Error::Value(format!(
                "{}: a slice acquired no phase-encode line (all zero).",
                id()
            )));
        }
        if support.iter().all(|&v| v) && !lines(&z, dims, !self.pe_last).iter().all(|&v| v) {
            let (pe, ro) = if self.pe_last { (-1, -2) } else { (-2, -1) };
            return Err(Error::Value(format!(
                "{}: every line along phase_encode_axis={pe} is acquired while the axis {ro} has \
                 empty lines; the declared phase-encode axis is the readout. Measure it with \
                 scripts/physics/measure_phase_encode_axis.py.",
                id()
            )));
        }
        Ok(support)
    }
}

impl Stage for AcquiredMeasurement {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        let key = source_key(|k| s.contains(k))?;
        let id = || file_id(s);
        let src = s.image(key)?;
        let x = src.data();
        let sh = x.shape().to_vec();
        let support = match x.dtype() {
            DType::F32 | DType::C64 => self.support::<f32>(x, &id)?,
            DType::F64 | DType::C128 => self.support::<f64>(x, &id)?,
            d => {
                return Err(Error::Type(format!(
                    "an acquired measurement reads float or complex k-space, not {}",
                    d.name()
                )));
            }
        };
        let (n1, n2, d) = (sh[1], sh[2], sh[3]);
        let mask = support_plane(&support, [n1, n2, d], self.pe_last, 1f32, 0f32);
        let new =
            |data: Array<'static>, kind| Image::new(data, Some(*src.affine()), kind, src.domain);
        let input = new(x.clone().into_owned(), Kind::Scalar)?;
        let measured = new(x.clone().into_owned(), Kind::Scalar)?;
        let label = Image::new(
            Array::owned(&[1, n1, n2, d], mask)?,
            Some(*src.affine()),
            Kind::Label,
            Domain::Image,
        )?;
        s.insert("input".into(), Entry::Image(input));
        s.insert("measured_kspace".into(), Entry::Image(measured));
        s.insert("mask".into(), Entry::Image(label));
        Ok(())
    }
}
