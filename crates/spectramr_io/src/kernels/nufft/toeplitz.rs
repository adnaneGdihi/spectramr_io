//! The normal operator `A^H W A` of one trajectory as a Toeplitz convolution (the owners'
//! `torchkbnufft.ToepNufft` with `calc_toeplitz_kernel`): `(A^H W A x)_n = sum_n' T(n - n') x_n'`
//! with `T(d) = sum_j w_j exp(+i k_j . d)`, `|d_a| < N_a`. `T` is the adjoint NUFFT of the
//! weights on a `2 N` image (grid `2 K`, the operator's own window), laid out circularly on the
//! `2 N` grid and transformed once ([`Toeplitz::new`]); applying it is one zero-padded DFT pair
//! (`kernels::fft`, `Conv::Plain`) and a multiply, against a forward and an adjoint NUFFT for the
//! direct pair. The padding is pruned: the forward row pass runs on the `N0` filled rows, the
//! inverse row pass on the `N0` kept rows, `2 N0 + 4 N1` line transforms instead of `4 N0 + 4 N1`.
//!
//! Equivalence: allclose. The kernel carries one NUFFT's window error (the direct pair carries
//! two); the tolerance against the direct pair and against the exact `A^H W A` is in the tests.
//! Bytes do not depend on the thread count (the DFT is `kernels::fft`'s, the multiply is per
//! cell). Items run one per thread with inline DFTs; a lone item threads its DFT passes only past
//! an 8 MiB grid (a lone 256 x 256 item, 2 MiB, measured 3.37 ms inline and 3.52 ms on 4 threads).
//! Peak memory: the kernel `8 (2 N0)(2 N1)` bytes, held; per call one `(2 N0, 2 N1)` grid per
//! thread and the DFT's scratch; while the kernel is built, a `2 N` plan and its `(4 N0, 4 N1)`
//! grid.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::try_for_each_run;
use super::super::fft::{Conv, Dir, transform_threads};
use super::ops::adjoint_into;
use super::plan::{Geometry, Plan};
use num_complex::Complex;

type C32 = Complex<f32>;

/// A lone item's grid at or above which its DFT passes run threaded.
const ONE_ITEM_PAR_BYTES: usize = 8 << 20;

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
        let ones = vec![C32::new(1.0, 0.0); plan.samples()];
        let mut t = vec![C32::new(0.0, 0.0); b0 * b1];
        adjoint_into(&plan, &ones, weights, &mut t, threads)?;
        drop(plan);
        // Image index p holds T(p - N); circulant cell m holds T(m) for m < N, T(m - 2N) above.
        // Lag -N lies outside |d| < N and has no +N partner, so its cells stay zero (as the
        // owners'): the apply never reads them, and the kernel stays Hermitian.
        let scale = (1.0 / (b0 as f64 * b1 as f64)) as f32;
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
        Ok(Toeplitz {
            image: (n0, n1),
            khat,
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
    let (k0, k1) = (2 * n0, 2 * n1);
    let per = n0 * n1;
    if !x.len().is_multiple_of(per) || x.len() != out.len() {
        return Err(Error::Value(format!(
            "Toeplitz input of {} and output of {} elements are not equal whole {n0}x{n1} \
             images",
            x.len(),
            out.len()
        )));
    }
    let (outer, inner) = if x.len() > per {
        (threads, 1)
    } else if 8 * k0 * k1 >= ONE_ITEM_PAR_BYTES {
        (1, threads)
    } else {
        (1, 1)
    };
    try_for_each_run(out, per, outer, |first, run| -> Result<()> {
        let mut g = vec![C32::new(0.0, 0.0); k0 * k1];
        let xs = &x[first * per..][..run.len()];
        for (xi, yi) in xs.chunks_exact(per).zip(run.chunks_exact_mut(per)) {
            one(image, khat, xi, yi, &mut g, inner)?;
        }
        Ok(())
    })
}

/// One item through the zero-padded DFT pair on the scratch grid `g`.
fn one(
    (n0, n1): (usize, usize),
    khat: &[C32],
    xi: &[C32],
    yi: &mut [C32],
    g: &mut [C32],
    threads: usize,
) -> Result<()> {
    let (k0, k1) = (2 * n0, 2 * n1);
    g.fill(C32::new(0.0, 0.0));
    for (row, src) in g.chunks_exact_mut(k1).zip(xi.chunks_exact(n1)) {
        row[..n1].copy_from_slice(src);
    }
    rows_fft(g, n0, k1, threads)?;
    cols_fft(g, k0, k1, threads)?;
    // The inverse DFT is the forward one of the conjugate (the 1 / N is in the kernel).
    g.iter_mut()
        .zip(khat)
        .for_each(|(v, k)| *v = (*v * k).conj());
    cols_fft(g, k0, k1, threads)?;
    rows_fft(g, n0, k1, threads)?;
    for (row, dst) in g.chunks_exact(k1).zip(yi.chunks_exact_mut(n1)) {
        for (d, s) in dst.iter_mut().zip(&row[..n1]) {
            *d = s.conj();
        }
    }
    Ok(())
}
