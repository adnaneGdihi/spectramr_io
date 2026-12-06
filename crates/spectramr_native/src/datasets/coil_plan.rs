//! `FastMRISubjectBuilder._composable_coil_processing`: a `coil_plan` without a legacy block mode,
//! on a `(C, H, W, D)` array, through the same kernels as `coil.rs`.
//!
//! - Real input with an even C is `[R0, I0, ..]` complex first; an odd C stays real (its
//!   image-domain combine of k-space is refused: the owner would push it through `ifft2c`'s re/im
//!   guessing).
//! - Compression: only `none` reaches here (the owner's `svd` and `gcc` refusals are the Python
//!   class's, at construction).
//! - Combine `rss` in the `source` domain (as stored), the `image` domain (an inverse FFT first
//!   for k-space), or back in `kspace` (the real RSS through `coils::kspace::rss_to_kspace` and its `Pairing`); `none`
//!   (and `sense`, kept for the recon stage) keeps the coils.
//! - Channels: `complex` as is; `real_interleaved` stacked `[Re c0, Im c0, ..]` in `float_dtype`;
//!   `magnitude` |x| (hypot) then `as_float`.
//!
//! Equivalence: allclose against the owner (`hypot` against torch's complex `abs`; FFTs where
//! the domain asks). Peak memory: the input, one complex copy of it, one FFT output.

use super::super::coils::kspace::{Pairing, coil_rss, rss_to_kspace};
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::elementwise::magnitude_threads;
use super::super::kernels::math::reduce::Magnitude;
use super::super::sample::Array;
use super::super::sample::array::{Data, PlaneElem};
use super::super::sample::layout::{channel_stacked_array, join_pairs, plane_after};
use super::super::sample::precision::PrecisionPlan;
use super::coil::{as_float, complex_rss, dims, one};
use super::held::held;
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombineIn {
    Keep,
    Source,
    Image,
    KSpace,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channels {
    Complex,
    RealInterleaved,
    Magnitude,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub combine: CombineIn,
    pub channels: Channels,
    pub pairing: Pairing,
}

impl Plan {
    /// `coil_plan.axes` past compression: `(combine, domain, channels)`.
    pub fn parse(combine: &str, domain: &str, channels: &str, pairing: Pairing) -> Result<Plan> {
        let combine = match (combine, domain) {
            ("none" | "sense", _) => CombineIn::Keep,
            ("rss", "source") => CombineIn::Source,
            ("rss", "image") => CombineIn::Image,
            ("rss", "kspace") => CombineIn::KSpace,
            _ => {
                return Err(Error::Value(format!(
                    "coil plan: combine {combine:?} in domain {domain:?} is not a plan axis"
                )));
            }
        };
        let channels = match channels {
            "complex" => Channels::Complex,
            "real_interleaved" => Channels::RealInterleaved,
            "magnitude" => Channels::Magnitude,
            c => {
                return Err(Error::Value(format!(
                    "coil plan: channels {c:?} is not a plan axis"
                )));
            }
        };
        Ok(Plan {
            combine,
            channels,
            pairing,
        })
    }
}

enum Combined<T> {
    Real(Vec<T>, [usize; 4]),
    Complex(Vec<Complex<T>>, [usize; 4]),
}

/// The real RSS of the input, an inverse FFT first for complex k-space.
fn combined_rss<T: FftReal + Real + Magnitude<R = T>>(
    x: &Combined<T>,
    is_kspace: bool,
) -> Result<Vec<T>>
where
    Complex<T>: Magnitude<R = T>,
{
    match x {
        Combined::Complex(z, s) => complex_rss(z, *s, is_kspace),
        Combined::Real(_, _) if is_kspace => Err(Error::Unsupported(
            "a coil plan's image-domain combine of real k-space (the owner reinterprets it)".into(),
        )),
        Combined::Real(r, s) => coil_rss(r, s[0], T::ZERO, 1),
    }
}

fn run<T: FftReal + Real + PlaneElem + Magnitude<R = T>>(
    x: Combined<T>,
    p: Plan,
    is_kspace: bool,
    precision: &PrecisionPlan,
) -> Result<Array<'static>>
where
    Complex<T>: Magnitude<R = T> + PlaneElem,
{
    let s = match &x {
        Combined::Real(_, s) | Combined::Complex(_, s) => *s,
    };
    let combined = match p.combine {
        CombineIn::Keep => x,
        CombineIn::Source => match &x {
            Combined::Complex(z, _) => Combined::Real(coil_rss(z, s[0], T::ZERO, 1)?, one(s)),
            Combined::Real(r, _) => Combined::Real(coil_rss(r, s[0], T::ZERO, 1)?, one(s)),
        },
        CombineIn::Image => Combined::Real(combined_rss(&x, is_kspace)?, one(s)),
        CombineIn::KSpace => {
            let (k, shape) = rss_to_kspace(combined_rss(&x, is_kspace)?, one(s), p.pairing, 1)?;
            Combined::Complex(k, shape)
        }
    };
    match (p.channels, combined) {
        (Channels::Complex, Combined::Complex(z, s)) => Array::owned(&s, z),
        (Channels::Complex | Channels::Magnitude, Combined::Real(r, s)) => {
            let a = Array::owned(&s, r)?;
            match p.channels {
                Channels::Magnitude => as_float(a, precision),
                _ => Ok(a),
            }
        }
        (Channels::RealInterleaved, Combined::Complex(z, s)) => {
            let out = channel_stacked_array(&z, &s)?;
            let to = precision.float_dtype(out.dtype());
            held(out, to)
        }
        (Channels::RealInterleaved, Combined::Real(..)) => Err(Error::Value(format!(
            "expected a complex tensor, got torch.{}",
            T::DTYPE.name()
        ))),
        (Channels::Magnitude, Combined::Complex(z, s)) => {
            let mut m = vec![T::ZERO; z.len()];
            magnitude_threads(&z, &mut m, 1)?;
            as_float(Array::owned(&s, m)?, precision)
        }
    }
}

pub fn apply(
    a: Array<'static>,
    p: Plan,
    is_kspace: bool,
    precision: &PrecisionPlan,
) -> Result<Array<'static>> {
    let s = dims(&a)?;
    let dt = a.dtype();
    macro_rules! real {
        ($src:expr, $T:ty) => {{
            if s[0] % 2 == 1 {
                return run(
                    Combined::Real($src.into_owned(), s),
                    p,
                    is_kspace,
                    precision,
                );
            }
            let mut z = vec![Complex::<$T>::new(0.0, 0.0); $src.len() / 2];
            join_pairs(&$src, plane_after(&s, 0), &mut z, |v| v);
            let half = [s[0] / 2, s[1], s[2], s[3]];
            run(Combined::Complex(z, half), p, is_kspace, precision)
        }};
    }
    match a.into_data() {
        Data::C64(z) => run(
            Combined::Complex(z.into_owned(), s),
            p,
            is_kspace,
            precision,
        ),
        Data::C128(z) => run(
            Combined::Complex(z.into_owned(), s),
            p,
            is_kspace,
            precision,
        ),
        Data::F32(r) => real!(r, f32),
        Data::F64(r) => real!(r, f64),
        _ => Err(Error::Unsupported(format!("a coil plan on {}", dt.name()))),
    }
}
