//! The normal operator `A^H W A` of one trajectory as a Toeplitz convolution (the owners'
//! `torchkbnufft.ToepNufft` with `calc_toeplitz_kernel`): `(A^H W A x)_n = sum_n' T(n - n') x_n'`
//! with `T(d) = sum_j w_j exp(+i k_j . d)`, `|d_a| < N_a`. `T` is the adjoint NUFFT of the
//! weights on a `2 N` image (grid `2 K`, the operator's own window), laid out circularly on the
//! `2 N` grid and transformed once ([`Toeplitz::new`]); applying it is one zero-padded DFT pair
//! and a multiply (`toeplitz_tiles`), against a forward and an adjoint NUFFT for the direct pair.
//! The padding is pruned: `2 N0 + 4 N1` line transforms instead of `4 N0 + 4 N1`.
//!
//! Equivalence: allclose. The kernel carries one NUFFT's window error (the direct pair carries
//! two); the tolerance against the direct pair and against the exact `A^H W A` is in the tests.
//! Bytes do not depend on the thread count. Items run one per thread; a lone item threads its
//! passes only past an 8 MiB grid.
//! Peak memory: the kernel `8 (2 N0)(2 N1)` bytes, held; per call its tiled copy and one
//! `(N0, 2 N1)` grid per thread; while the kernel is built, a `2 N` plan and its `(4 N0, 4 N1)`
//! grid.

use super::super::super::core::error::{Error, Result};
use super::super::fft::{Conv, Dir, transform_threads};
use super::ops::adjoint_into;
use super::plan::{Geometry, Plan};
use super::toeplitz_tiles::Tiled;
use num_complex::Complex;

type C32 = Complex<f32>;

/// `A^H W A` of one trajectory on an `(N0, N1)` image.
pub struct Toeplitz {
    image: (usize, usize),
    /// The DFT of the circulant kernel on the `(2 N0, 2 N1)` grid, times `1 / (4 N0 N1)`.
    khat: Vec<C32>,
}

/// The unnormalised forward DFT along rows `[0, rows)` of a `(K0, K1)` grid.
fn rows_fft(g: &mut [C32], rows: usize, k1: usize, t: usize) -> Result<()> {
    let (head, _) = g.split_at_mut(rows * k1);
    transform_threads(None, head, &[rows, k1], &[1], Dir::Forward, Conv::Plain, t)
}

/// The unnormalised forward DFT along every column of a `(K0, K1)` grid.
fn cols_fft(g: &mut [C32], k0: usize, k1: usize, t: usize) -> Result<()> {
    transform_threads(None, g, &[1, k0, k1], &[1], Dir::Forward, Conv::Plain, t)
}

/// The kernel DFTs on the `(2 N0, 2 N1)` grid, times `1 / (4 N0 N1)`, of `count` sets of complex
/// weights: `sample(i, c)` writes set `i`'s factor of `weights` (1 when absent).
pub fn khats(
    geo: Geometry,
    (k0, k1): (&[f32], &[f32]),
    weights: Option<&[f32]>,
    count: usize,
    sample: impl Fn(usize, &mut [C32]),
    threads: usize,
) -> Result<Vec<Vec<C32>>> {
    let (n0, n1) = geo.image;
    let twice = |v: usize| {
        v.checked_mul(2)
            .ok_or_else(|| Error::Value(format!("Toeplitz size {v} overflows")))
    };
    let (b0, b1) = (twice(n0)?, twice(n1)?);
    let big = Geometry::new(
        (b0, b1),
        (twice(geo.grid.0)?, twice(geo.grid.1)?),
        geo.window,
    )?;
    let plan = Plan::new(big, k0, k1, threads)?;
    let mut c = vec![C32::new(0.0, 0.0); plan.samples()];
    let mut t = vec![C32::new(0.0, 0.0); b0 * b1];
    let scale = (1.0 / (b0 as f64 * b1 as f64)) as f32;
    (0..count)
        .map(|i| {
            sample(i, &mut c);
            adjoint_into(&plan, &c, weights, &mut t, threads)?;
            // Image index p holds T(p - N); circulant cell m holds T(m) for m < N, T(m - 2N)
            // above. Lag -N lies outside |d| < N and has no +N partner, so its cells stay zero (as
            // the owners'): the apply never reads them, and the kernel stays Hermitian.
            let mut khat = vec![C32::new(0.0, 0.0); b0 * b1];
            for (m0, row) in khat
                .chunks_exact_mut(b1)
                .enumerate()
                .filter(|(m0, _)| *m0 != n0)
            {
                let src = &t[((m0 + n0) % b0) * b1..][..b1];
                for (m1, v) in row.iter_mut().enumerate().filter(|(m1, _)| *m1 != n1) {
                    *v = src[(m1 + n1) % b1];
                }
            }
            rows_fft(&mut khat, b0, b1, threads)?;
            cols_fft(&mut khat, b0, b1, threads)?;
            khat.iter_mut().for_each(|v| *v *= scale);
            Ok(khat)
        })
        .collect()
}

impl Toeplitz {
    /// The kernel of the trajectory `k0`, `k1` with `weights` (1 when absent) for `geo`'s image,
    /// built on a `2 N` image with `geo`'s oversampling and window.
    pub fn new(
        geo: Geometry,
        k0: &[f32],
        k1: &[f32],
        weights: Option<&[f32]>,
        threads: usize,
    ) -> Result<Self> {
        let ones = |_, c: &mut [C32]| c.fill(C32::new(1.0, 0.0));
        let mut khat = khats(geo, (k0, k1), weights, 1, ones, threads)?;
        Ok(Toeplitz {
            image: geo.image,
            khat: khat.swap_remove(0),
        })
    }

    pub fn image(&self) -> (usize, usize) {
        self.image
    }

    /// Bytes the kernel holds.
    pub fn bytes(&self) -> usize {
        8 * self.khat.len()
    }

    /// The kernel's DFT on the `(2 N0, 2 N1)` grid, times `1 / (4 N0 N1)`.
    pub fn khat(&self) -> &[C32] {
        &self.khat
    }

    /// [`apply_khat_into`] with this operator's kernel.
    pub fn apply_into(&self, x: &[C32], out: &mut [C32], threads: usize) -> Result<()> {
        apply_khat_into(self.image, &self.khat, x, out, threads)
    }

    /// The kernel's DFT, owned (no copy).
    pub fn into_khat(self) -> Vec<C32> {
        self.khat
    }
}

/// Refuses a kernel that is not one `(2 N0, 2 N1)` grid.
fn check_khat((n0, n1): (usize, usize), khat: &[C32]) -> Result<()> {
    let cells = n0
        .checked_mul(n1)
        .and_then(|c| c.checked_mul(4))
        .ok_or_else(|| Error::Value(format!("Toeplitz image {n0}x{n1} overflows")))?;
    if n0 == 0 || n1 == 0 || khat.len() != cells {
        return Err(Error::Value(format!(
            "Toeplitz kernel of {} elements is not the {}x{} grid of a {n0}x{n1} image",
            khat.len(),
            2 * n0,
            2 * n1
        )));
    }
    Ok(())
}

/// `A^H W A x` for every `(N0, N1)` item of `x` into `out`, with the kernel DFT `khat` as
/// [`Toeplitz::khat`] returns it (built here, on the device, or stored). [`Toeplitz::apply_into`]
/// delegates here.
pub fn apply_khat_into(
    image: (usize, usize),
    khat: &[C32],
    x: &[C32],
    out: &mut [C32],
    threads: usize,
) -> Result<()> {
    check_khat(image, khat)?;
    let (n0, n1) = image;
    let per = n0 * n1;
    if !x.len().is_multiple_of(per) || x.len() != out.len() {
        return Err(Error::Value(format!(
            "Toeplitz input of {} and output of {} elements are not equal whole {n0}x{n1} \
             images",
            x.len(),
            out.len()
        )));
    }
    Tiled::new(image, 1, |_| khat, threads).apply(|_| None, x, out, threads)
}
