//! ESPIRiT sensitivity maps: `coil_sensitivity.estimate_csm_espirit` for one item, the maps the
//! data-layer transform `espirit_sensitivity.py` computes at load time.
//!
//! Same steps, another route through the middle. The owner takes the SVD of the calibration
//! matrix `A` (`(patches, k k C)`), FFTs every kept right singular vector to a full `(C, H, W)`
//! image, and forms the per-pixel Gram `M_q = G_q G_q^H` from that `(keep, C, H, W)` stack. Here
//! the kept vectors are the eigenvectors of `conj(A^H A)` (`linalg::gram` of `A^T`, then
//! `Eigh::top_subspace` or MKL `zheevr`; keep `lambda > sigma^2 lambda_max`, i.e.
//! `s > sigma s_max`), and since `M_q` depends on them only through `P = sum_v v v^H`, `M_q` is
//! the 2-D DFT of the `(2k-1)^2` cross-correlation of `P`, evaluated row by row. Both are invariant to the phase of each singular vector. Then, per pixel,
//! the leading eigenpair of `M_q` (`espirit_pixel`), the soft weight
//! `clamp((lambda - t) / (1 - t), 0, 1)`, and the phase of the reference coil removed.
//! Everything is float64; the output is complex64 like the owner's for complex64 input.
//!
//! Equivalence (`native/tests/test_coils.py`): the maps within `ESPIRIT_TOL` of the owner's
//! (complex64 FFT, Gram and LAPACK eigh). The output is phase-canonical (reference coil real and
//! non-negative), so it compares elementwise; a pixel whose two leading eigenvalues coincide has
//! no unique map in either implementation.
//! Peak memory: `A^T` (`k^2 C x patches`), `P` (`(k^2 C)^2`), the correlation (`(2k-1)^2 C^2`), a
//! pixel-major copy of the output, and one row of `C x C` matrices per thread. The owner holds the
//! `(keep, C, H, W)` image stack and the `(H W, C, C)` Gram.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::linalg::gram::gram_threads;
use super::super::kernels::linalg::{C64, Eigh, Planes};
use super::espirit_dft::{QB, RowDft};
use super::espirit_pixel::Pixel;
use num_complex::Complex;
use std::ops::Range;

type Gram = fn(
    Planes<'_, f32>,
    (usize, usize, usize),
    Range<usize>,
    Option<&[u8]>,
    bool,
    &mut [C64],
    usize,
) -> Result<usize>;
/// `(a, n, rel, max_keep, vecs) -> keep`: the eigenvectors of every eigenvalue above `rel` times
/// the largest (at most `max_keep`, at least one) as rows of `vecs`, largest first.
type CalibEigh = fn(&[C64], usize, f64, usize, &mut Vec<C64>) -> Result<usize>;

fn subspace_native(
    a: &[C64],
    n: usize,
    rel: f64,
    max_keep: usize,
    v: &mut Vec<C64>,
) -> Result<usize> {
    Ok(Eigh::new(n).top_subspace(a, rel, max_keep, v)?.1)
}

/// The same selection from MKL's full decomposition.
#[cfg(feature = "mkl")]
fn subspace_mkl(a: &[C64], n: usize, rel: f64, max_keep: usize, v: &mut Vec<C64>) -> Result<usize> {
    let (mut lam, mut all) = (vec![0f64; n], vec![C64::default(); n * n]);
    super::super::kernels::mkl::eigh::eigh(a, n, &mut lam, &mut all)?;
    let top = lam[n - 1];
    let cut = super::super::kernels::linalg::keep_threshold(rel, top, n);
    let kept = lam.iter().rev().take_while(|&&l| l > cut).count();
    let keep = kept.min(max_keep).max(1);
    v.clear();
    for col in (n - keep..n).rev() {
        v.extend((0..n).map(|i| all[i * n + col]));
    }
    Ok(keep)
}

/// The owner's settings (`estimate_csm_espirit` keywords of the same names).
#[derive(Clone, Copy, Debug)]
pub struct Espirit {
    pub kernel_size: usize,
    pub sigma_threshold: f64,
    pub eigen_threshold: f64,
    pub phase_ref_coil: usize,
    pub max_n_keep: Option<usize>,
}

/// One image row's subspace outputs: the null-space projectors `(W, C, C)` and the two leading
/// eigenvalues `(W,)`.
type SubRow<'a> = (&'a mut [Complex<f32>], &'a mut [f32], &'a mut [f32]);

/// The `(2k-1)^2 x C x C` correlation `R[dy, dx, c, d] = sum_a P[(a, c), (a + delta, d)] / k^2`
/// of the kept calibration subspace of `acs` `(C, ah, aw)`; also returns the number kept.
fn correlation(
    acs: &[Complex<f32>],
    c: usize,
    ah: usize,
    aw: usize,
    e: &Espirit,
    threads: usize,
    (gram, calib_eigh): (Gram, CalibEigh),
) -> Result<(Vec<C64>, usize)> {
    let k = e.kernel_size;
    let (rows, cols) = ((ah + 1).saturating_sub(k), (aw + 1).saturating_sub(k));
    let (patches, u) = (rows * cols, k * k * c);
    if k == 0 || patches < u {
        return Err(Error::Value(format!(
            "ESPIRiT calibration is rank-deficient: {patches} ACS patches ({ah}x{aw}, kernel {k}) \
             < {u} unknowns (kernel²·coils = {k}²·{c}); reduce kernel_size or widen the ACS"
        )));
    }
    let mut at = vec![Complex::<f32>::default(); u * patches];
    for (p, (py, px)) in (0..rows)
        .flat_map(|y| (0..cols).map(move |x| (y, x)))
        .enumerate()
    {
        for ky in 0..k {
            for kx in 0..k {
                for ch in 0..c {
                    at[((ky * k + kx) * c + ch) * patches + p] =
                        acs[(ch * ah + py + ky) * aw + px + kx];
                }
            }
        }
    }
    let mut g = vec![C64::default(); u * u];
    gram(
        Planes::Complex(&at),
        (1, u, patches),
        0..patches,
        None,
        false,
        &mut g,
        threads,
    )?;
    drop(at);
    let mut v = Vec::new();
    let rel = e.sigma_threshold * e.sigma_threshold;
    let keep = calib_eigh(&g, u, rel, e.max_n_keep.unwrap_or(usize::MAX), &mut v)?;
    // Summed smallest kept eigenvalue first, the order of the full decomposition's columns.
    for (i, row) in g.chunks_exact_mut(u).enumerate() {
        for (j, p) in row.iter_mut().enumerate() {
            *p = (0..keep)
                .rev()
                .map(|r| v[r * u + i] * v[r * u + j].conj())
                .sum();
        }
    }
    let span = 2 * k - 1;
    let mut r = vec![C64::default(); span * span * c * c];
    let scale = 1.0 / (k * k) as f64;
    for (a, (ay, ax)) in (0..k).flat_map(|y| (0..k).map(move |x| (y, x))).enumerate() {
        for (b, (by, bx)) in (0..k).flat_map(|y| (0..k).map(move |x| (y, x))).enumerate() {
            let slot = ((by + k - 1 - ay) * span + bx + k - 1 - ax) * c * c;
            for ch in 0..c {
                let row = &g[(a * c + ch) * u + b * c..][..c];
                for (d, &p) in row.iter().enumerate() {
                    r[slot + ch * c + d] += p * scale;
                }
            }
        }
    }
    Ok((r, keep))
}

/// `estimate_csm_espirit(kspace[None], C, ...)[0]` for `kspace` `(C, H, W)` (DC at the centre) with
/// the ACS window `rows`, `cols`, into `maps` `(C, H, W)`. Returns the number of kept vectors.
/// Under the MKL backend (`kernels::backend`) the calibration eigh is MKL `zheevr` (and its Gram
/// `zherk`), the per-pixel matrices along each row are `zgemm` (`espirit_dft`), and so is the
/// per-pixel top pair from 16 coils (`espirit_pixel`); a required MKL that cannot open raises.
pub fn espirit_threads(
    kspace: &[Complex<f32>],
    shape: (usize, usize, usize),
    rows: Range<usize>,
    cols: Range<usize>,
    e: &Espirit,
    maps: &mut [Complex<f32>],
    threads: usize,
) -> Result<usize> {
    espirit_subspace_threads(kspace, shape, rows, cols, e, maps, None, threads)
}

/// The subspace outputs of one item, pixel-major: the null-space projectors `(H, W, C, C)`
/// (`I - V V^H` over the eigenvectors at or above `eigen_threshold`) and the leading and second
/// eigenvalues `(H, W)`.
pub struct Subspace<'a> {
    pub null_projector: &'a mut [Complex<f32>],
    pub leading: &'a mut [f32],
    pub second: &'a mut [f32],
}

/// [`espirit_threads`] that also fills `sub` (which needs two coils or more).
#[allow(clippy::too_many_arguments)]
pub fn espirit_subspace_threads(
    kspace: &[Complex<f32>],
    shape: (usize, usize, usize),
    rows: Range<usize>,
    cols: Range<usize>,
    e: &Espirit,
    maps: &mut [Complex<f32>],
    sub: Option<Subspace<'_>>,
    threads: usize,
) -> Result<usize> {
    let mkl = super::super::kernels::backend::use_mkl()?;
    #[cfg(feature = "mkl")]
    let solvers: (Gram, CalibEigh) = if mkl {
        (gram_threads::<f32>, subspace_mkl)
    } else {
        (gram_threads::<f32>, subspace_native)
    };
    #[cfg(not(feature = "mkl"))]
    let solvers: (Gram, CalibEigh) = (gram_threads::<f32>, subspace_native);
    espirit_with(
        kspace, shape, rows, cols, e, maps, sub, threads, solvers, mkl,
    )
}

/// [`espirit_threads`] on the hand-written Gram and eigh: the reference the MKL build is measured
/// against until the owner re-pins its digests.
#[cfg(feature = "mkl")]
pub fn espirit_threads_native(
    kspace: &[Complex<f32>],
    shape: (usize, usize, usize),
    rows: Range<usize>,
    cols: Range<usize>,
    e: &Espirit,
    maps: &mut [Complex<f32>],
    threads: usize,
) -> Result<usize> {
    let solvers: (Gram, CalibEigh) = (
        super::super::kernels::linalg::gram::gram_threads_native::<f32>,
        subspace_native,
    );
    espirit_with(
        kspace, shape, rows, cols, e, maps, None, threads, solvers, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn espirit_with(
    kspace: &[Complex<f32>],
    (c, h, w): (usize, usize, usize),
    rows: Range<usize>,
    cols: Range<usize>,
    e: &Espirit,
    maps: &mut [Complex<f32>],
    sub: Option<Subspace<'_>>,
    threads: usize,
    solvers: (Gram, CalibEigh),
    pixel_mkl: bool,
) -> Result<usize> {
    if kspace.len() != c * h * w || maps.len() != c * h * w || rows.end > h || cols.end > w {
        return Err(Error::Value(format!(
            "kspace/maps must be ({c}, {h}, {w}) with the ACS inside"
        )));
    }
    if e.phase_ref_coil >= c || e.eigen_threshold.is_nan() || e.eigen_threshold >= 1.0 {
        return Err(Error::Value(
            "phase_ref_coil must be a coil and eigen_threshold < 1".into(),
        ));
    }
    let (ah, aw) = (rows.len(), cols.len());
    let mut acs = Vec::with_capacity(c * ah * aw);
    for ch in 0..c {
        for y in rows.clone() {
            acs.extend_from_slice(&kspace[(ch * h + y) * w..][cols.clone()]);
        }
    }
    let (r, keep) = correlation(&acs, c, ah, aw, e, threads, solvers)?;
    let span = 2 * e.kernel_size - 1;
    let off = e.kernel_size as isize - 1;
    let tw = |q: usize, n: usize, d: usize| {
        let t = -2.0
            * std::f64::consts::PI
            * ((q as isize - (n / 2) as isize) * (d as isize - off)) as f64
            / n as f64;
        C64::new(t.cos(), t.sin())
    };
    let wx: Vec<C64> = (0..w)
        .flat_map(|q| (0..span).map(move |d| tw(q, w, d)))
        .collect();
    let mut pix = vec![Complex::<f32>::default(); h * w * c];
    let cc = c * c;
    let subs: Vec<Option<SubRow<'_>>> = match sub {
        None => (0..h).map(|_| None).collect(),
        Some(s) => {
            if c < 2
                || s.null_projector.len() != h * w * cc
                || s.leading.len() != h * w
                || s.second.len() != h * w
            {
                return Err(Error::Value(format!(
                    "the subspace outputs need two coils or more and ({h}, {w}, {c}, {c}), \
                     ({h}, {w}), ({h}, {w})"
                )));
            }
            s.null_projector
                .chunks_exact_mut(w * cc)
                .zip(s.leading.chunks_exact_mut(w))
                .zip(s.second.chunks_exact_mut(w))
                .map(|((n, l), s)| Some((n, l, s)))
                .collect()
        }
    };
    let mut lines: Vec<_> = pix.chunks_exact_mut(w * c).zip(subs).collect();
    scoped_par::try_for_each_run(&mut lines, 1, threads, |first, out| -> Result<()> {
        let (mut t, mut mb) = (
            vec![C64::default(); span * cc],
            vec![C64::default(); QB * cc],
        );
        let mut eigh = Pixel::new(c, pixel_mkl)?;
        let dft = RowDft::new(pixel_mkl)?;
        let mut full = subspace::PixelSubspace::new(c);
        for (i, (row, sub)) in out.iter_mut().enumerate() {
            t.iter_mut().for_each(|z| *z = C64::default());
            for dy in 0..span {
                let f = tw(first + i, h, dy);
                for (z, &rv) in t.iter_mut().zip(&r[dy * span * cc..][..span * cc]) {
                    *z += f * rv;
                }
            }
            for (blk, pxs) in row.chunks_mut(QB * c).enumerate() {
                let n = pxs.len() / c;
                let q0 = blk * QB;
                dft.apply(
                    &wx[q0 * span..(q0 + n) * span],
                    &t,
                    span,
                    cc,
                    &mut mb[..n * cc],
                )?;
                for (q, (px, m)) in pxs.chunks_exact_mut(c).zip(mb.chunks_exact(cc)).enumerate() {
                    if let Some((null, lead, second)) = sub {
                        let at = q0 + q;
                        let out = &mut null[at * cc..(at + 1) * cc];
                        (lead[at], second[at]) = full.write(m, e.eigen_threshold, out)?;
                    }
                    let (lam, v) = eigh.top(m)?;
                    let wt =
                        ((lam - e.eigen_threshold) / (1.0 - e.eigen_threshold)).clamp(0.0, 1.0);
                    let rf = v[e.phase_ref_coil];
                    let abs_rf = crate::kernels::math::exact::cabs(rf);
                    let ph = if abs_rf > 0.0 {
                        rf.conj() / abs_rf
                    } else {
                        C64::new(1.0, 0.0)
                    };
                    for (ch, o) in px.iter_mut().enumerate() {
                        let z = v[ch] * ph * wt;
                        *o = Complex::new(z.re as f32, z.im as f32);
                    }
                }
            }
        }
        Ok(())
    })?;
    for (p, px) in pix.chunks_exact(c).enumerate() {
        for (ch, &z) in px.iter().enumerate() {
            maps[ch * h * w + p] = z;
        }
    }
    Ok(keep)
}

pub mod subspace;
