//! Coil combinations that start and end in k-space, on `(C, H, W, D)` complex data: the one owner
//! of the steps `CoilCombineTransform` (`transforms::project::combine`) and the fastMRI dataset
//! head mount (`transforms::project::coil_head`) both chain, and of the M4Raw phase-reference combine.
//!
//! The centred 2-D transform over H and W is `kernels::fft::fft2c` (in place).
//!
//! - [`coil_rss`]: `sqrt(sum_c |x_c|^2 + eps)` over axis 0, `math::reduce::rss_eps_threads`
//!   (bitwise torch's outer-dimension sum).
//! - [`image_rss`], [`image_rss_pairs`]: the coil RSS of the inverse transform; one thread takes
//!   one coil image at a time through `math::coil_sum`, with the same bits.
//! - [`rss_to_kspace`]: a real RSS `(1, H, W, D)` back to k-space under a [`Pairing`]: the owners
//!   hand the real RSS to `fft2c`, whose `_to_complex` (`fft_ops.py:69`) reads an even slice
//!   count as interleaved re/im (`SliceInterleave`, `D' = D / 2`); `ZeroImag` keeps `D' = D`.
//!   They agree when D is odd, which includes every slice record.
//! - [`reference_coils`]: `m4raw_dataset._reference_coils` of one repetition, per slice the coil
//!   of most k-space energy, ties to the lowest index: the one owner of the reference choice.
//! - [`phase_reference_rss`]: `m4raw_dataset._rss_combine`, `rss * exp(j angle(I_ref))` with
//!   `I_ref` each slice's coil of a given [`reference_coils`].
//!
//! Elementwise over the image plane, so results do not depend on the thread count. Peak memory:
//! the coil images (one of them in a one-thread image RSS) plus the combined output.

use super::super::core::error::{Error, Result};
use super::super::core::names::{List, Names};
use super::super::kernels::fft::{Dir, FftReal, fft2c, fft2c_into, route};
use super::super::kernels::math::Real;
use super::super::kernels::math::coil_sum::{COIL_GROUP, add_coil, finish_rss};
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

/// The coil RSS `(groups, H, W, D)` of `s = (C, H, W, D)` coils holding one coil image at a time,
/// which `image(k, buf)` writes: [`grouped_rss`] bit for bit, without the `C` images in memory.
/// `None` where the whole array goes at once: more than one thread (the coils are the parallel
/// units), a shape MKL transforms as one batch, or sizes the whole-array path refuses.
fn coilwise_rss<T: FftReal + Real>(
    s: [usize; 4],
    groups: usize,
    threads: usize,
    mut image: impl FnMut(usize, &mut [Complex<T>]) -> Result<()>,
) -> Result<Option<Vec<T>>>
where
    Complex<T>: Elem<R = T>,
{
    let [c, h, w, d] = s;
    let post = h * w * d;
    let refused = c * post == 0 || groups == 0 || !c.is_multiple_of(groups);
    if threads > 1 || refused || (d == 1 && route::to_mkl(&[c, h, w], &[1, 2])?) {
        return Ok(None);
    }
    let per = c / groups;
    let mut img = vec![Complex::new(T::ZERO, T::ZERO); post];
    let mut part = vec![T::ZERO; if per > COIL_GROUP { post } else { 0 }];
    let mut out = vec![T::ZERO; groups * post];
    for (g, acc) in out.chunks_exact_mut(post).enumerate() {
        for i in 0..per {
            image(g * per + i, &mut img)?;
            add_coil(acc, &mut part, i, &img);
        }
        finish_rss(acc, &mut part, T::ZERO);
    }
    Ok(Some(out))
}

/// [`image_rss_owned`] of `k` kept by its caller: the inverse transform reads `k` out of place.
pub fn image_rss<T: FftReal + Real>(
    k: &[Complex<T>],
    s: [usize; 4],
    groups: usize,
    threads: usize,
) -> Result<Vec<T>>
where
    Complex<T>: Elem<R = T>,
{
    let (post, dims) = (s[1] * s[2] * s[3], (s[1], s[2], s[3]));
    let coil = |c: usize, img: &mut [Complex<T>]| {
        fft2c_into(&k[c * post..(c + 1) * post], img, dims, Dir::Inverse, 1)
    };
    if let Some(r) = coilwise_rss(s, groups, threads, coil)? {
        return Ok(r);
    }
    let mut img = vec![Complex::new(T::ZERO, T::ZERO); k.len()];
    fft2c_into(k, &mut img, dims, Dir::Inverse, threads)?;
    grouped_rss(&img, s[0], groups, T::ZERO, threads)
}

/// [`image_rss`] of re/im-interleaved coils `x` `(2C, H, W, D)`, each element through `f`.
pub fn image_rss_pairs<S: Copy, T: FftReal + Real>(
    x: &[S],
    s: [usize; 4],
    groups: usize,
    threads: usize,
    f: impl Fn(S) -> T,
) -> Result<Vec<T>>
where
    Complex<T>: Elem<R = T>,
{
    let (post, dims) = (s[1] * s[2] * s[3], (s[1], s[2], s[3]));
    let coil = |c: usize, img: &mut [Complex<T>]| {
        join_pairs(&x[2 * c * post..2 * (c + 1) * post], post, img, &f);
        fft2c(img, dims, Dir::Inverse, 1)
    };
    if let Some(r) = coilwise_rss(s, groups, threads, coil)? {
        return Ok(r);
    }
    let mut z = vec![Complex::new(T::ZERO, T::ZERO); x.len() / 2];
    join_pairs(x, post, &mut z, f);
    image_rss_owned(z, s, groups, threads)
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

/// `m4raw_dataset._reference_coils([k])` of one repetition `(S, C, H, W)`: per slice the coil of
/// most k-space energy `sum |k|^2` (Parseval: image energy), ties to the lowest index and a NaN
/// energy winning as in `torch.argmax`. Summed in float64 (the owner: in the data's dtype).
pub fn reference_coils<T: Real>(k: &[Complex<T>], s: [usize; 4]) -> Result<Vec<usize>> {
    let [n, c, h, w] = s;
    let block = c * h * w;
    if block == 0 || k.len() != n * block {
        return Err(Error::Value(format!(
            "reference_coils: {} k-space values do not fill a non-empty {s:?}",
            k.len()
        )));
    }
    let energy = |coil: &[Complex<T>]| -> f64 {
        coil.iter()
            .map(|z| z.re.to_f64().powi(2) + z.im.to_f64().powi(2))
            .sum()
    };
    let beats = |e: f64, best: f64| e > best || (e.is_nan() && !best.is_nan());
    Ok(k.chunks_exact(block)
        .map(|slice| {
            let mut coils = slice.chunks_exact(h * w).map(energy).enumerate();
            let first = coils.next().map_or(0.0, |(_, e)| e);
            coils
                .fold(
                    (0, first),
                    |b, (i, e)| if beats(e, b.1) { (i, e) } else { b },
                )
                .0
        })
        .collect())
}

/// `m4raw_dataset._rss_combine(k, refs)` of `(S, C, H, W)` k-space: `(S, H, W)` single-coil
/// k-space, `refs` one coil per slice ([`reference_coils`]). The reference coil's phase is taken
/// in float64 (the owner: float32 `angle`, `exp`).
pub fn phase_reference_rss<T: FftReal + Real>(
    k: &[Complex<T>],
    s: [usize; 4],
    refs: &[usize],
    threads: usize,
) -> Result<Vec<Complex<T>>>
where
    Complex<T>: Elem<R = T>,
{
    let [n, c, h, w] = s;
    let plane = h * w;
    let fits = plane > 0 && k.len() == n * c * plane;
    if !fits || refs.len() != n || refs.iter().any(|&r| r >= c) {
        return Err(Error::Value(format!(
            "phase_reference_rss: ref_coils must name one of {c} coils for each of {n} slices of \
             {} values, got {} references",
            k.len(),
            refs.len()
        )));
    }
    let mut img = k.to_vec();
    fft2c(&mut img, (h, w, 1), Dir::Inverse, threads)?;
    let eps = <T as Real>::from_f64(1e-12);
    let mut out = vec![Complex::new(T::ZERO, T::ZERO); n * plane];
    for ((sl, row), &r) in out.chunks_exact_mut(plane).enumerate().zip(refs) {
        let coils = &img[sl * c * plane..(sl + 1) * c * plane];
        let mag = coil_rss(coils, c, eps, 1)?;
        let reference = &coils[r * plane..(r + 1) * plane];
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
