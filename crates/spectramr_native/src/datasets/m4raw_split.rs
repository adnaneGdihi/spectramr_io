//! The split target modes of `M4RawRepetitionDataset` (`_SINGLE_REP_SPLIT_MODES`): input and
//! target are two halves of the input repetition (`_load_item`'s split branch), made after the
//! owner's first-repetition check and before the coil combine.
//!
//! - Support (`_pe_support`): the phase-encode (last) columns holding any non-zero sample; none
//!   raises the owner's `ValueError`.
//! - `r2r` (`_recorrupt_r2r`, `M4RawNoiseSampler.recorrupt`): `z = L w` per pixel, `w` circular
//!   complex standard normal `(re + i im) / sqrt 2` in float64 ordered `(S, H, W, C)`, `L` the
//!   entry's derived `r2r_factor` (the owner's `coil_noise_factor` of the committed or the scan's
//!   stored covariance, computed by the shell); `z` cast to the k-space dtype and zeroed outside
//!   the support; the halves `y + alpha z` and `y - z / alpha`.
//! - `nullspace_r2r`: `m4raw_nullspace`.
//!
//! Draws: Philox streams `m4raw.r2r` and `m4raw.null_direction` keyed on the draw scope's root and
//! pass and the item (`m4raw_draw::seed`), real parts then imaginary parts as the owner's two
//! `torch.randn` calls; a draw outside a draw scope raises. The owner draws from torch's global
//! generator, so the halves are distribution-only equal; given the same draws, allclose (float32
//! FFTs, sums in another order). Peak memory: the input, both halves, one slice's work in float64.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::rng::Stream;
use super::super::sample::array::PlaneElem;
use super::super::sample::{Array, Meta};
use super::family::Key;
use super::index::Entry;
use super::m4raw_draw::seed;
use super::m4raw_nullspace::{as_z, split};
use super::m4raw_target::{Options as Target, Reps, TargetMode};
use super::options::Options as Opts;
use num_complex::Complex;

pub(super) type Z = Complex<f64>;
pub(super) type Halves<T> = (Vec<Complex<T>>, Vec<Complex<T>>);

pub const OP_R2R: &str = "m4raw.r2r";
pub const OP_NULL: &str = "m4raw.null_direction";
pub const FACTOR: &str = "r2r_factor";
pub const WHITENER: &str = "split_whitener";
pub const WHITENER_INV: &str = "split_whitener_inv";

#[derive(Clone, Copy, Debug)]
enum Mode {
    R2r { alpha: f64 },
    Nullspace { angle: f64 },
}

/// How the input repetition is split, and whether `input_measured` (the acquired repetition) is
/// served beside it (the owner's `consumes_measured_input(transform)`, derived by the shell).
#[derive(Clone, Copy, Debug)]
pub struct Split {
    mode: Mode,
    pub measured: bool,
}

impl Split {
    pub fn parse(o: &Opts<'_>, t: &Target) -> Result<Option<Split>> {
        let measured = o.given("input_measured") && o.flag("input_measured")?;
        let mode = match t.target {
            TargetMode::R2r => Mode::R2r {
                alpha: o.float("r2r_alpha")?,
            },
            TargetMode::NullspaceR2r => Mode::Nullspace {
                angle: o.float("r2r_split_angle_deg")?,
            },
            m => {
                if measured || o.given("r2r_alpha") || o.given("r2r_split_angle_deg") {
                    return Err(Error::Value(format!(
                        "M4Raw input_measured, r2r_alpha and r2r_split_angle_deg are read under \
                         target_mode r2r and nullspace_r2r only, not {m:?}"
                    )));
                }
                return Ok(None);
            }
        };
        match mode {
            Mode::R2r { alpha } if alpha.is_nan() || alpha <= 0.0 => {
                return Err(Error::Value(format!(
                    "R2R alpha must be > 0 (it divides the target), got {alpha}."
                )));
            }
            Mode::Nullspace { angle } if !(angle > 0.0 && angle < 90.0) => {
                return Err(Error::Value(format!(
                    "split angle {angle} deg is outside (0, 90): at either end one half carries \
                     all of the signal's noise and the other divides by zero."
                )));
            }
            Mode::Nullspace { .. } if !t.coil_maps => {
                return Err(Error::Unsupported(
                    "M4Raw target_mode='nullspace_r2r' without coil maps (the owner runs ESPIRiT \
                     per item)"
                        .into(),
                ));
            }
            _ => {}
        }
        Ok(Some(Split { mode, measured }))
    }

    /// The two halves of `reps`' input (`(S, C, H, W)`); `maps` are the store's under the null space.
    pub fn halves<T>(
        &self,
        idx: usize,
        e: &Entry,
        reps: &Reps<T>,
        maps: Option<&Array<'static>>,
        key: &Key,
    ) -> Result<Halves<T>>
    where
        T: FftReal + Real + PlaneElem,
        Complex<T>: PlaneElem,
    {
        let Some(coils) = reps.coils else {
            return Err(Error::Value(format!(
                "[M4Raw] {}: a split target splits coil-resolved (S, C, H, W) k-space, and this \
                 k-space has no coil axis",
                reps.context
            )));
        };
        let y = reps.input();
        let s4 = reps.shape4();
        let support = pe_support(y, s4[3])?;
        match self.mode {
            Mode::R2r { alpha } => {
                let l = matrix(e, FACTOR, coils, true)?;
                let stream = Stream::from_seed(seed(key, None, idx, OP_R2R)?);
                r2r(y, s4, &support, &l, alpha, &stream)
            }
            Mode::Nullspace { angle } => {
                let maps = maps.ok_or_else(|| {
                    Error::Value("[M4Raw] nullspace_r2r needs the store's coil maps".into())
                })?;
                let w = matrix(e, WHITENER, coils, false)?;
                let w_inv = matrix(e, WHITENER_INV, coils, false)?;
                let stream = Stream::from_seed(seed(key, None, idx, OP_NULL)?);
                let maps = as_z(maps)?;
                split(y, s4, &support, &maps, (&w, &w_inv), angle, &stream)
            }
        }
    }
}

/// `_pe_support`: whether each last-axis column holds a non-zero sample (a NaN sum is not `> 0`).
fn pe_support<T: Real>(y: &[Complex<T>], w: usize) -> Result<Vec<bool>> {
    let mut any = vec![false; w];
    let mut nan = vec![false; w];
    for (i, z) in y.iter().enumerate() {
        let a = T::hypot(z.re, z.im);
        nan[i % w] |= a.is_nan();
        any[i % w] |= a > T::ZERO;
    }
    let support: Vec<bool> = any.iter().zip(&nan).map(|(&a, &n)| a && !n).collect();
    if !support.iter().any(|&b| b) {
        return Err(Error::Value(
            "[M4Raw] found no sampled phase-encode columns in this group (the whole k-space is \
             zero). Splitting it would train on noise alone."
                .into(),
        ));
    }
    Ok(support)
}

/// The entry's derived `(C, C, 2)` float64 matrix `name`, row-major; a coil-count mismatch raises
/// the sampler's text (`r2r`) or the whitener's.
fn matrix(e: &Entry, name: &str, coils: usize, r2r: bool) -> Result<Vec<Z>> {
    let Some((_, Meta::Floats { shape, values, .. })) = e.derived.iter().find(|(k, _)| k == name)
    else {
        return Err(Error::Value(format!("{}: no derived {name}", e.path)));
    };
    let [a, b, 2] = shape[..] else {
        return Err(Error::Value(format!("{name} is (C, C, 2), got {shape:?}")));
    };
    if a != b {
        return Err(Error::Value(format!("{name} is (C, C, 2), got {shape:?}")));
    }
    if a != coils && r2r {
        return Err(Error::Value(format!(
            "coil dimension shape[-3]={coils} does not match the covariance ({a} coils). The R2R \
             identity Sigma_z = Sigma_n holds per coil; mismatched coils mean the wrong noise \
             model, not a broadcastable one. Serve the coils uncombined \
             (data.coils.processing_mode: none)."
        )));
    }
    if a != coils {
        return Err(Error::Value(format!(
            "covariance ({a}, {a}) does not describe {coils} coils."
        )));
    }
    Ok(values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| Z::new(re, im))
        .collect())
}

pub(super) fn cast<T: Real>(z: Z) -> Complex<T> {
    Complex::new(T::from_f64(z.re), T::from_f64(z.im))
}

/// `M4RawNoiseSampler.recorrupt` with the draws of `stream`, one slice of `w` at a time.
fn r2r<T: Real>(
    y: &[Complex<T>],
    [s, c, h, w]: [usize; 4],
    support: &[bool],
    l: &[Z],
    alpha: f64,
    stream: &Stream,
) -> Result<Halves<T>> {
    let (plane, n) = (h * w, s * h * w * c);
    let (a, root2) = (T::from_f64(alpha), 2f64.sqrt());
    let mut first = y.to_vec();
    let mut second = y.to_vec();
    let (mut re, mut im) = (vec![0.0; plane * c], vec![0.0; plane * c]);
    for si in 0..s {
        let at = (si * plane * c) as u64;
        stream.fill_normal_f64(at, &mut re)?;
        stream.fill_normal_f64(n as u64 + at, &mut im)?;
        for p in 0..plane {
            if !support[p % w] {
                continue;
            }
            let wv: Vec<Z> = (0..c)
                .map(|j| Z::new(re[p * c + j], im[p * c + j]) / root2)
                .collect();
            for ci in 0..c {
                let z = (0..c).fold(Z::new(0.0, 0.0), |acc, j| acc + l[ci * c + j] * wv[j]);
                let z = cast::<T>(z);
                let i = (si * c + ci) * plane + p;
                let yi = y[i];
                first[i] = Complex::new(yi.re + z.re * a, yi.im + z.im * a);
                second[i] = Complex::new(yi.re - z.re / a, yi.im - z.im / a);
            }
        }
    }
    Ok((first, second))
}
