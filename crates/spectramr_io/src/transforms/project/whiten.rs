//! `CoilWhitening` (`data/transforms/coil_whitening.py`): every coil-carrying image mixed by the
//! ZCA `Sigma^{-1/2}` (`kernels::linalg::zca`, of the kept block when `coil_keep` drops coils),
//! through `kernels::linalg::mix`; the maps renormalised to unit coil-RSS (`coils::combine`,
//! via the coil-selection stage's `set_coil_maps`); `noise_covariance` the kept identity;
//! `Sigma^{1/2}` published as `coil_unwhitener` and the `coil_whitening_record` stamp.
//!
//! As the owner, the whitener is rounded to complex64 and widened to the data's precision;
//! `Sigma` is the committed matrix (given at construction, complex128) or the subject's
//! `noise_covariance` (`scan`), whose dtype sets the Hermitian tolerance. The owner caches one
//! basis per covariance and keep set; this recomputes it per call (one `C x C` eigh). The
//! owner mixes with MKL `cgemm`; `mix` sums coils in order, so the outputs agree to the rounding
//! of a `C`-term sum (`native/tests/test_linalg.py`). Peak memory: one output per coil image.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::linalg::mix::mix_threads;
use super::super::super::kernels::linalg::zca::zca;
use super::super::super::kernels::linalg::{C64, Planes, PlanesMut};
use super::super::super::kernels::math::Real;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::stage::{Stage, StageCtx, put_computed};
use super::coils::{
    COIL_KEEP_KEY, FULL_COIL_REFERENCE_KEY, MAGNITUDE_MAPS, MAPS, NOISE, set_coil_maps, unit_rss,
};
use num_complex::Complex;

pub const STAMP_KEY: &str = "coil_whitening_record";
pub const UNWHITENER_KEY: &str = "coil_unwhitener";
pub(crate) const MAX_CONDITION: f64 = 1e6;

pub struct CoilWhitening {
    /// The committed `Sigma` (row-major `C x C`), or `None` for the subject's own (`scan`).
    pub committed: Option<Vec<C64>>,
    pub source: String,
    pub non_coil: Vec<String>,
}

/// `cov` as complex128 values and the machine epsilon of the dtype it arrived in.
fn covariance(cov: &Array<'_>) -> Result<(Vec<C64>, f64)> {
    Ok(match cov.dtype() {
        DType::C64 => {
            let v = cov.view::<Complex<f32>>()?;
            let v = v.iter().map(|z| C64::new(z.re as f64, z.im as f64));
            (v.collect(), f32::EPSILON as f64)
        }
        DType::C128 => (cov.view::<C64>()?.to_vec(), f64::EPSILON),
        DType::F32 => {
            let v = cov.view::<f32>()?.iter().map(|&x| C64::new(x as f64, 0.0));
            (v.collect(), f32::EPSILON as f64)
        }
        DType::F64 => {
            let v = cov.view::<f64>()?.iter().map(|&x| C64::new(x, 0.0));
            (v.collect(), f64::EPSILON)
        }
        d => {
            return Err(Error::Type(format!(
                "noise_covariance must be float or complex, not {}",
                d.name()
            )));
        }
    })
}

/// `whiten_coils`: `y = M x` along the coil axis, `x` complex `(C, ...)` or interleaved `(2C, ...)`.
fn whitened(
    x: &Array<'_>,
    m: &[Complex<f32>],
    coils: usize,
    threads: usize,
) -> Result<Array<'static>> {
    fn run<T: Real + PlaneElem>(
        x: &Array<'_>,
        m: &[Complex<f32>],
        c: usize,
        complex: bool,
        t: usize,
    ) -> Result<Array<'static>>
    where
        Complex<T>: PlaneElem,
    {
        let m: Vec<Complex<T>> = m
            .iter()
            .map(|z| Complex::new(T::from_f64(z.re as f64), T::from_f64(z.im as f64)))
            .collect();
        let post = x.len() / if complex { c } else { 2 * c };
        if complex {
            let mut out = vec![Complex::new(T::ZERO, T::ZERO); x.len()];
            let xs = Planes::Complex(x.view::<Complex<T>>()?);
            mix_threads(
                &m,
                false,
                xs,
                (1, c, post),
                c,
                PlanesMut::Complex(&mut out),
                t,
            )?;
            Array::owned(x.shape(), out)
        } else {
            let mut out = vec![T::ZERO; x.len()];
            let xs = Planes::Pairs(x.view::<T>()?);
            mix_threads(
                &m,
                false,
                xs,
                (1, c, post),
                c,
                PlanesMut::Pairs(&mut out),
                t,
            )?;
            Array::owned(x.shape(), out)
        }
    }
    match x.dtype() {
        DType::C64 | DType::F32 => run::<f32>(x, m, coils, x.dtype().is_complex(), threads),
        DType::C128 | DType::F64 => run::<f64>(x, m, coils, x.dtype().is_complex(), threads),
        d => Err(Error::Type(format!(
            "coil data must be float or complex, not {}",
            d.name()
        ))),
    }
}

impl Stage for CoilWhitening {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if s.contains(MAGNITUDE_MAPS) && !s.contains(MAPS) {
            return Err(Error::Value(format!(
                "coil_whitening found '{MAGNITUDE_MAPS}' without '{MAPS}': a magnitude map cannot \
                 be whitened, since |W S| needs the phase of S."
            )));
        }
        let keep: Option<Vec<bool>> = match s.array(COIL_KEEP_KEY) {
            Some((k, _)) => {
                let k: Vec<bool> = k.bytes().iter().map(|&b| b != 0).collect();
                (!k.iter().all(|&b| b)).then_some(k)
            }
            None => None,
        };
        let (cov, eps) = match (&self.committed, s.array(NOISE)) {
            (Some(c), _) => (c.clone(), f64::EPSILON),
            (None, Some((cov, false))) => covariance(cov)?,
            (None, _) => {
                return Err(Error::Value(
                    "coil_whitening source: scan needs the scan's noise_covariance in the \
                     subject; the M4Raw loader publishes it when data.coils.whitening.source is \
                     scan and data.noise_covariance_root names the store."
                        .into(),
                ));
            }
        };
        let n = (cov.len() as f64).sqrt().round() as usize;
        let basis = zca(&cov, n, keep.as_deref(), eps, MAX_CONDITION)?;
        let narrow = |v: &[C64]| -> Vec<Complex<f32>> {
            v.iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect()
        };
        let whiten = narrow(&basis.whiten);
        let names: Vec<String> = (s.images(false).iter())
            .map(|(n, _)| n.to_string())
            .filter(|k| {
                !self.non_coil.contains(k) && k != MAGNITUDE_MAPS && k != FULL_COIL_REFERENCE_KEY
            })
            .collect();
        for name in &names {
            let data = s.image(name)?.data();
            let per_coil = if data.dtype().is_complex() { 1 } else { 2 };
            let sh = data.shape();
            if sh.len() != 4 || sh[0] != per_coil * n {
                let shown: Vec<f64> = sh.iter().map(|&d| d as f64).collect();
                return Err(Error::Value(format!(
                    "coil_whitening cannot whiten '{name}': shape {} is not {n} coils ({} \
                     channels). Name it in NON_COIL_KEYS if it is not coil data.",
                    pyrepr::tuple(&shown, true),
                    per_coil * n
                )));
            }
            let out = whitened(data, &whiten, n, ctx.threads)?;
            put_computed(s, name, out)?;
        }
        if s.contains(MAPS) {
            let unit = unit_rss(s.image(MAPS)?.data(), ctx.threads)?;
            set_coil_maps(s, MAPS, unit, ctx.threads)?;
        }
        if let Some((cov, false)) = s.array(NOISE) {
            let eye = identity(cov.dtype(), n, keep.as_deref())?;
            s.insert_array(NOISE, eye, false);
        }
        let unwhiten = Array::owned(&[n, n], narrow(&basis.unwhiten))?;
        s.insert_array(UNWHITENER_KEY, unwhiten, false);
        let stamp = format!("zca;source={};coils={n}", self.source);
        s.insert(
            STAMP_KEY.into(),
            super::super::super::sample::subject::Entry::Meta(Meta::Str(stamp)),
        );
        Ok(())
    }
}

/// `_Basis.noise_covariance`: the `n x n` identity in `dtype`, zero on dropped coils.
fn identity(dtype: DType, n: usize, keep: Option<&[bool]>) -> Result<Array<'static>> {
    let on = |i: usize| keep.is_none_or(|k| k[i]);
    macro_rules! eye {
        ($T:ty, $one:expr, $zero:expr) => {{
            let v: Vec<$T> = (0..n * n)
                .map(|t| {
                    if t / n == t % n && on(t % n) {
                        $one
                    } else {
                        $zero
                    }
                })
                .collect();
            Array::owned(&[n, n], v)
        }};
    }
    match dtype {
        DType::C64 => eye!(Complex<f32>, Complex::new(1.0, 0.0), Complex::new(0.0, 0.0)),
        DType::C128 => eye!(C64, C64::new(1.0, 0.0), C64::new(0.0, 0.0)),
        DType::F32 => eye!(f32, 1.0, 0.0),
        DType::F64 => eye!(f64, 1.0, 0.0),
        d => Err(Error::Type(format!(
            "noise_covariance must be float or complex, not {}",
            d.name()
        ))),
    }
}
