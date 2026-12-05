//! `AcquiredMeasurement` (`data/transforms/acquired_measurement.py:51`): the file's own k-space
//! (`kspace_raw`, else `kspace`; neither raises) is the measurement. `input` and an independent
//! copy `measured_kspace` are that k-space, and `mask` is the float32 label `(1, n1, n2, D)` of its
//! acquired phase-encode lines per slice (`acquired_pe_support`, `support_volume`).
//!
//! A line is acquired when the sum of `|z|` over coils and the other in-plane axis is `> 0`
//! (`core/acquired_lines.py:21`), so one NaN in it makes it unacquired. `|z|` is torch's
//! vectorised `sqrt(re^2 + im^2)` in the data's precision, so a coefficient whose square
//! underflows counts as zero. A real input is Re/Im-interleaved coils (an odd count raises). The
//! owner's two guards are kept: a slice with no line, and a fully sampled phase-encode axis
//! beside an empty readout line (a swapped declared axis). Peak memory: one copy of the k-space.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::image::{Domain, Image, Kind};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx};
use num_complex::Complex;

pub struct AcquiredMeasurement {
    /// `phase_encode_axis == -1`: lines index axis 2; `-2`: axis 1.
    pub pe_last: bool,
}

/// `(re, im)` of coil `c` at flat in-coil offset `q`, from a complex or an interleaved array.
fn pairs<T: Real + PlaneElem>(x: &Array<'_>) -> Result<(Vec<T>, Vec<T>, usize)>
where
    Complex<T>: PlaneElem,
{
    let sh = x.shape();
    if x.dtype().is_complex() {
        let v = x.view::<Complex<T>>()?;
        return Ok((
            v.iter().map(|z| z.re).collect(),
            v.iter().map(|z| z.im).collect(),
            sh[0],
        ));
    }
    if !sh[0].is_multiple_of(2) {
        return Err(Error::Value(format!(
            "An acquired measurement needs multi-coil k-space; {} real channels is an odd \
             count, a combined image.",
            sh[0]
        )));
    }
    let v = x.view::<T>()?;
    let block = v.len() / sh[0];
    let (mut re, mut im) = (
        Vec::with_capacity(v.len() / 2),
        Vec::with_capacity(v.len() / 2),
    );
    for coil in v.chunks_exact(2 * block) {
        re.extend_from_slice(&coil[..block]);
        im.extend_from_slice(&coil[block..]);
    }
    Ok((re, im, sh[0] / 2))
}

/// `acquired_lines` per slice `d` along axis 2 (`last`) or 1: `(D, n)` row-major.
fn lines<T: Real>(re: &[T], im: &[T], c: usize, dims: [usize; 3], last: bool) -> Vec<bool> {
    let [n1, n2, d] = dims;
    let n = if last { n2 } else { n1 };
    // Per (slice, line): (saw a NaN, saw a non-zero).
    let mut acc = vec![(false, false); d * n];
    for k in 0..c * n1 * n2 * d {
        let (i, j, s) = ((k / (n2 * d)) % n1, (k / d) % n2, k % d);
        let m = re[k] * re[k] + im[k] * im[k];
        let a = &mut acc[s * n + if last { j } else { i }];
        a.0 |= m.is_nan();
        a.1 |= m > T::ZERO;
    }
    acc.into_iter().map(|(nan, nz)| nz && !nan).collect()
}

fn file_id(s: &Subject<'_>) -> String {
    match s.get("file_id") {
        None => "?".into(),
        Some(Entry::Meta(Meta::Str(v))) => v.clone(),
        Some(Entry::Meta(Meta::Int(v))) => v.to_string(),
        Some(Entry::Meta(Meta::Float(v))) => pyrepr::float(*v),
        Some(Entry::Meta(Meta::Bool(v))) => (if *v { "True" } else { "False" }).into(),
        Some(Entry::Meta(Meta::None)) => "None".into(),
        Some(_) => "<file_id not a scalar>".into(),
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
        let (re, im, c) = pairs::<T>(x)?;
        let support = lines(&re, &im, c, dims, self.pe_last);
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
        if support.iter().all(|&v| v) && !lines(&re, &im, c, dims, !self.pe_last).iter().all(|&v| v)
        {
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
        let key = if s.contains("kspace_raw") {
            "kspace_raw"
        } else {
            "kspace"
        };
        if !s.contains(key) {
            return Err(Error::Value(
                "An acquired measurement reads the file's k-space, and the subject carries none."
                    .into(),
            ));
        }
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
        let n = if self.pe_last { n2 } else { n1 };
        let mut mask = vec![0f32; n1 * n2 * d];
        for (k, m) in mask.iter_mut().enumerate() {
            let (i, j, z) = (k / (n2 * d), (k / d) % n2, k % d);
            *m = f32::from(u8::from(support[z * n + if self.pe_last { j } else { i }]));
        }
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
