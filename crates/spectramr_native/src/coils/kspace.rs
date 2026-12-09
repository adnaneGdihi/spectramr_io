//! Coil combinations that start and end in k-space, on `(C, H, W, D)` complex data: the one owner
//! of the steps `CoilCombineTransform` (`transforms::project::combine`) and the fastMRI dataset
//! head mount (`transforms::project::coil_head`) both chain, and of the M4Raw phase-reference combine.
//!
//! The centred 2-D transform over H and W is `kernels::fft::fft2c` (in place).
//!
//! - [`coil_rss`]: `sqrt(sum_c |x_c|^2 + eps)` over axis 0, `math::reduce::rss_eps_threads`
//!   (bitwise torch's outer-dimension sum).
//! - [`rss_to_kspace`]: a real RSS `(1, H, W, D)` back to k-space under a [`Pairing`]: the owners
//!   hand the real RSS to `fft2c`, whose `_to_complex` (`fft_ops.py:69`) reads an even slice
//!   count as interleaved re/im (`SliceInterleave`, `D' = D / 2`); `ZeroImag` keeps `D' = D`.
//!   They agree when D is odd, which includes every slice record.
//! - [`phase_reference_rss`]: `m4raw_dataset._rss_combine`, `rss * exp(j angle(I_ref))` with the
//!   reference the coil of largest mean magnitude over every slice of the tensor.
//!
//! Elementwise over the image plane, so results do not depend on the thread count. Peak memory:
//! the coil images plus the combined output.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::pairs::join_pairs;
use super::super::kernels::math::reduce::rss_eps_threads;
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    SliceInterleave,
    ZeroImag,
}

impl Pairing {
    pub const NAMES: [(&str, Pairing); 2] = [
        ("slice_interleave", Pairing::SliceInterleave),
        ("zero_imag", Pairing::ZeroImag),
    ];

    const TABLE: Names<Pairing> = Names::pairs(
        &Self::NAMES,
        "rss_volume_pairing {name:?}: one of 'slice_interleave' (the owner's), 'zero_imag'",
        List::Plain,
    );

    pub fn parse(s: &str) -> Result<Pairing> {
        Ok(Self::TABLE.parse(s)?)
    }
}

/// `sqrt(sum_c |x_c|^2 + eps)` over each of `groups` equal groups of the `c` coils of `src`
/// `(c, post)`, coil-major: `(groups, post)`. The one coil-axis RSS of the image domain.
pub fn grouped_rss<M: Elem>(
    src: &[M],
    c: usize,
    groups: usize,
    eps: M::R,
    threads: usize,
) -> Result<Vec<M::R>> {
    if groups == 0 || !c.is_multiple_of(groups) {
        return Err(Error::Value(format!(
            "{c} coils do not split into {groups} equal groups"
        )));
    }
    let post = src.len().checked_div(c).unwrap_or(0);
    let mut out = vec![M::R::ZERO; groups * post];
    rss_eps_threads(src, &[groups, c / groups, post], 1, eps, &mut out, threads)?;
    Ok(out)
}

/// [`grouped_rss`] of one group: `sqrt(sum_c |x_c|^2 + eps)` of `c` coils of `post` values each.
pub fn coil_rss<M: Elem>(src: &[M], c: usize, eps: M::R, threads: usize) -> Result<Vec<M::R>> {
    grouped_rss(src, c, 1, eps, threads)
}

/// The real RSS `r` of shape `(1, H, W, D)` in k-space: `(1, H, W, D')` complex under `pairing`.
pub fn rss_to_kspace<T: FftReal + Real>(
    r: Vec<T>,
    s: [usize; 4],
    pairing: Pairing,
    threads: usize,
) -> Result<(Vec<Complex<T>>, [usize; 4])> {
    let (mut z, d) = if pairing == Pairing::SliceInterleave && s[3].is_multiple_of(2) {
        if s[2] == 2 {
            return Err(Error::Unsupported(
                "rss with the owner's pairing on W = 2 (read as a trailing re/im pair)".into(),
            ));
        }
        let mut z = vec![Complex::new(T::ZERO, T::ZERO); r.len() / 2];
        join_pairs(&r, 1, &mut z, |v| v);
        (z, s[3] / 2)
    } else {
        let z = r.into_iter().map(|v| Complex::new(v, T::ZERO)).collect();
        (z, s[3])
    };
    let shape = [1, s[1], s[2], d];
    fft2c(&mut z, (s[1], s[2], d), Dir::Forward, threads)?;
    Ok((z, shape))
}

/// [`image_rss_owned`] of a copy of `k`, for a caller that keeps its k-space.
pub fn image_rss<T: FftReal + Real>(
    k: &[Complex<T>],
    s: [usize; 4],
    groups: usize,
    threads: usize,
) -> Result<Vec<T>>
where
    Complex<T>: Elem<R = T>,
{
    image_rss_owned(k.to_vec(), s, groups, threads)
}

/// The coil RSS `(groups, H, W, D)` of k-space `(C, H, W, D)` in the image domain: `ifft2c` in
/// place over the owned buffer, then [`grouped_rss`] (`groups = 1`: the whole coil set).
pub fn image_rss_owned<T: FftReal + Real>(
    mut k: Vec<Complex<T>>,
    s: [usize; 4],
    groups: usize,
    threads: usize,
) -> Result<Vec<T>>
where
    Complex<T>: Elem<R = T>,
{
    fft2c(&mut k, (s[1], s[2], s[3]), Dir::Inverse, threads)?;
    grouped_rss(&k, s[0], groups, T::ZERO, threads)
}

/// k-space `(C, H, W, D)` to its coil RSS back in k-space: [`image_rss`], [`rss_to_kspace`].
pub fn kspace_rss<T: FftReal + Real>(
    k: &[Complex<T>],
    s: [usize; 4],
    pairing: Pairing,
    threads: usize,
) -> Result<(Vec<Complex<T>>, [usize; 4])>
where
    Complex<T>: Elem<R = T>,
{
    rss_to_kspace(image_rss(k, s, 1, threads)?, s, pairing, threads)
}

/// `m4raw_dataset._rss_combine` of `(S, C, H, W)` k-space: `(S, H, W)` single-coil k-space. The
/// reference coil's phase is taken in float64 (the owner: float32 `angle`, `exp`).
pub fn phase_reference_rss<T: FftReal + Real>(
    k: &[Complex<T>],
    s: [usize; 4],
    threads: usize,
) -> Result<Vec<Complex<T>>>
where
    Complex<T>: Elem<R = T>,
{
    let [n, c, h, w] = s;
    let plane = h * w;
    let mut img = k.to_vec();
    fft2c(&mut img, (h, w, 1), Dir::Inverse, threads)?;
    let mut energy = vec![0f64; c];
    for (i, z) in img.iter().enumerate() {
        energy[(i / plane) % c] += z.magnitude().to_f64();
    }
    let ref_coil = (0..c).fold(0, |best, i| if energy[i] > energy[best] { i } else { best });
    let eps = <T as Real>::from_f64(1e-12);
    let mut out = vec![Complex::new(T::ZERO, T::ZERO); n * plane];
    for (sl, row) in out.chunks_exact_mut(plane).enumerate() {
        let coils = &img[sl * c * plane..(sl + 1) * c * plane];
        let mag = coil_rss(coils, c, eps, 1)?;
        let reference = &coils[ref_coil * plane..(ref_coil + 1) * plane];
        for ((o, &m), z) in row.iter_mut().zip(&mag).zip(reference) {
            let phase = z.im.to_f64().atan2(z.re.to_f64());
            let m = m.to_f64();
            *o = Complex::new(
                <T as Real>::from_f64(m * phase.cos()),
                <T as Real>::from_f64(m * phase.sin()),
            );
        }
    }
    fft2c(&mut out, (h, w, 1), Dir::Forward, threads)?;
    Ok(out)
}
