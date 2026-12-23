//! Batched complex128 dense matrices and the Hankel lifting: what the structured low-rank methods
//! need beyond [`Space`]. The host half is `dense_host.rs`, the CUDA one
//! `backend/cuda/solvers/lowrank_dense.rs`.

use crate::core::error::Result;
use crate::kernels::linalg::C64;
use crate::solvers::space::{C32, Space};

/// The block-Hankel matrix of a `(coils, h, w)` k-space: a row per window position, a column per
/// `(coil, a, b)`, `a < kernel.0`, `b < kernel.1`.
#[derive(Clone, Copy, Debug)]
pub struct Hankel {
    pub coils: usize,
    pub h: usize,
    pub w: usize,
    pub kernel: (usize, usize),
}

impl Hankel {
    pub fn rows(&self) -> usize {
        (self.h - self.kernel.0 + 1) * (self.w - self.kernel.1 + 1)
    }

    pub fn cols(&self) -> usize {
        self.coils * self.kernel.0 * self.kernel.1
    }

    /// Elements of one item's k-space.
    pub fn samples(&self) -> usize {
        self.coils * self.h * self.w
    }
}

/// One matrix of a batch, or its conjugate transpose.
#[derive(Clone, Copy)]
pub struct Op<'a, M> {
    pub m: &'a M,
    pub at: usize,
    pub adjoint: bool,
}

pub fn n<M>(m: &M, at: usize) -> Op<'_, M> {
    Op {
        m,
        at,
        adjoint: false,
    }
}

pub fn h<M>(m: &M, at: usize) -> Op<'_, M> {
    Op {
        m,
        at,
        adjoint: true,
    }
}

/// Row-major complex128 matrices `(count, rows, cols)` and float64 rows `(count, len)`.
pub trait Dense: Space {
    /// Whether a product costs far less than a full decomposition, so that the subspace check of
    /// [`super::ritz::Ritz`] may spend more of them and try again after failing.
    const TIGHT: bool = false;
    type Mat;
    type Real;
    /// The work areas of the eigendecomposition and the products.
    type Work;

    /// Copies to and from the host, a sync on CUDA; `None` while measuring.
    fn fetch(&self, a: &Self::Mat) -> Result<Option<Vec<C64>>>;
    /// The threads of work a method does on fetched copies; 1 beside a device.
    fn host_threads(&self) -> usize;
    fn fetch_vector(&self, x: &Self::Vector) -> Result<Option<Vec<C32>>>;
    fn store(&self, values: &[C32], x: &mut Self::Vector) -> Result<()>;
    fn mat(&self, count: usize, rows: usize, cols: usize) -> Result<Self::Mat>;
    fn reals(&self, count: usize, len: usize) -> Result<Self::Real>;

    /// Work areas for [`Dense::eigh`] of up to `count` `n x n` matrices and for [`Dense::gemm`].
    fn work(&self, count: usize, n: usize) -> Result<Self::Work>;
    /// `c[at] = alpha op(a) op(b) + beta c[at]`.
    fn gemm(
        &self,
        work: &Self::Work,
        alpha: f64,
        a: Op<Self::Mat>,
        b: Op<Self::Mat>,
        beta: f64,
        c: (&mut Self::Mat, usize),
    ) -> Result<()>;
    /// Ascending eigenvalues and eigenvectors of the Hermitian `a`, lower triangle read. With
    /// `flags`, `w` and `v` are defined for the matrices whose flag is nonzero only.
    fn eigh(
        &self,
        work: &Self::Work,
        a: &Self::Mat,
        w: &mut Self::Real,
        v: &mut Self::Mat,
        flags: Option<&Self::Scalars>,
    ) -> Result<()>;
    /// `theta`, `u` = the last `k` eigenvalues of `w` and columns of `v`, `k` those of `u`, for the
    /// flagged matrices.
    fn take_top(
        &self,
        w: &Self::Real,
        v: &Self::Mat,
        flags: &Self::Scalars,
        theta: &mut Self::Real,
        u: &mut Self::Mat,
    ) -> Result<()>;
    /// `out = beta out + alpha a diag(d)`.
    fn copy_mat(&self, a: &Self::Mat, out: &mut Self::Mat) -> Result<()>;
    fn scale_cols(
        &self,
        alpha: f64,
        a: &Self::Mat,
        d: Option<&Self::Real>,
        beta: f64,
        out: &mut Self::Mat,
    ) -> Result<()>;
    /// `y <- y D L^-H` with `D = diag(gram)^-1/2` and `L L^H = D gram D`, so that with
    /// `gram = y^H y` the columns of `y` become orthonormal. A breakdown leaves NaN.
    fn orthonormalize(&self, gram: &mut Self::Mat, y: &mut Self::Mat) -> Result<()>;
    /// `out = d[j]`.
    fn entry(&self, d: &Self::Real, j: usize, out: &Self::Scalars) -> Result<()>;
    /// `g[j]` = 1 where column `j` of the `len` is kept: the last `rank`, or with a threshold
    /// those with `theta[j] > t^2 theta[len - 1]`.
    fn gains(&self, theta: &Self::Real, keep: Keep, g: &mut Self::Real) -> Result<()>;
    /// `out = 1 - sum_j g[j] theta[j] / trace(a)`, 0 for a zero trace.
    fn tail(
        &self,
        a: &Self::Mat,
        theta: &Self::Real,
        g: &Self::Real,
        out: &Self::Scalars,
    ) -> Result<()>;
    /// `out` = the Frobenius norm of the columns `from..` of `a`.
    fn frobenius(&self, a: &Self::Mat, from: usize, out: &Self::Scalars) -> Result<()>;

    /// `lifted[0]` = the Hankel matrix of item `item` of `x`.
    fn lift(
        &self,
        hankel: &Hankel,
        x: &Self::Vector,
        item: usize,
        lifted: &mut Self::Mat,
    ) -> Result<()>;
    /// `gram[item] = H^H H` of the Hankel matrix of that item; `lifted` is scratch, and `true`
    /// says it holds that matrix.
    fn hankel_gram(
        &self,
        hankel: &Hankel,
        x: &Self::Vector,
        item: usize,
        (lifted, work): (&mut Self::Mat, &Self::Work),
        gram: &mut Self::Mat,
    ) -> Result<bool> {
        self.lift(hankel, x, item, lifted)?;
        self.gemm(work, 1.0, h(lifted, 0), n(lifted, 0), 0.0, (gram, item))?;
        Ok(true)
    }
    /// Item `item` of `x` = the mean of `lifted[0]` over the entries that hold each sample: the
    /// pseudo-inverse of [`Dense::lift`].
    fn unlift(
        &self,
        hankel: &Hankel,
        lifted: &Self::Mat,
        item: usize,
        x: &mut Self::Vector,
    ) -> Result<()>;
}

#[derive(Clone, Copy, Debug)]
pub enum Keep {
    Rank(usize),
    /// Relative to the largest singular value.
    Threshold(f64),
}
