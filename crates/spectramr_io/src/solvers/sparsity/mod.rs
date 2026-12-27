//! Lane: sparsity beyond an orthonormal basis, without a trained network. Redundant frames as
//! analysis operators ([`frame`]: the undecimated wavelet and a compactly supported shearlet
//! system) for the primal-dual and ADMM solvers, and a dictionary learned from the image under
//! reconstruction ([`dlmri`]).
//!
//! Left out for patents in force: K-SVD (US 8,165,215), whose place in `dlmri` the older method of
//! optimal directions takes; transform learning (US 9,734,601); the fast discrete curvelet
//! transform (US 7,840,625); ALOHA, the weighted block-Hankel completion of k-space
//! (US 9,978,160).

use super::lowrank::dense::Dense;
use super::space::C32;
use crate::core::error::Result;

mod coding;
mod dlmri;
pub mod filters;
pub mod frame;
mod host;
mod host_coding;
mod shearlet_sense_admm;
mod shearlet_sense_pdhg;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_coding;
mod uwt_sense_admm;
mod uwt_sense_pdhg;

/// The most atoms of one patch: a kernel holds their Cholesky factor per thread. `SP_MAX_T` in
/// `sparsity.cu`.
pub const MAX_SPARSITY: usize = 16;

/// The patches and atoms of a learned dictionary: `side^2` pixels by `atoms`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patches {
    pub plane: (usize, usize),
    pub side: usize,
    pub atoms: usize,
}

impl Patches {
    /// Pixels of a patch.
    pub fn pixels(&self) -> usize {
        self.side * self.side
    }

    /// Patches of a plane: one starts at every pixel and wraps at the edges.
    pub fn count(&self) -> usize {
        self.plane.0 * self.plane.1
    }
}

/// A least-squares dictionary times `shift.1 shift.0`, the ridge its inverse carries as a factor.
pub struct Fitted<'a, M, S> {
    pub atoms: &'a M,
    pub shift: (&'a S, f64),
}

/// What this lane needs from a backend. A patch matrix is held as planes: plane `p` has pixel `p`
/// of the patch that starts at each position, so a product with a dictionary is `mix_basis`.
pub trait Ops: Dense {
    /// One complex vector for every item. Setup only: it takes a buffer.
    fn shared(&self, values: &[C32]) -> Result<Self::Vector>;
    /// `y` = every patch of the image `x`.
    fn patches(&self, g: &Patches, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `x` = the mean over the patches that hold each pixel: the adjoint of [`Ops::patches`] over
    /// `side^2`, and its pseudo-inverse.
    fn overlap(&self, g: &Patches, y: &Self::Vector, x: &mut Self::Vector) -> Result<()>;
    /// Complex64 elements per item that [`Ops::cross`] needs as `work`.
    fn cross_work(&self, points: usize, rows: usize, cols: usize) -> usize;
    /// `out = A B^H`, `(rows, cols)`, of `rows` and `cols` planes of `points` elements, summed in
    /// complex128.
    fn cross(
        &self,
        points: usize,
        a: (&Self::Vector, usize),
        b: (&Self::Vector, usize),
        work: (&Self::Work, &mut Self::Vector),
        out: &mut Self::Mat,
    ) -> Result<()>;
    /// `d` = the columns of `new` over their norms. One of at most 1e-10 of the factor `new` carries
    /// (an atom no patch uses: a least-squares atom has a norm near 1) or not finite stays, and
    /// without `new` all do. `wide` = `d` in complex128.
    fn atoms(
        &self,
        g: &Patches,
        new: Option<Fitted<Self::Mat, Self::Scalars>>,
        d: &mut Self::Vector,
        wide: &mut Self::Mat,
    ) -> Result<()>;
    /// Orthogonal matching pursuit of every patch: at most `sparsity` atoms, fewer once the squared
    /// residual is at most the item's `floor`. `corr = D^H Y`, `gram = D^H D`; `codes` are `atoms`
    /// planes.
    fn pursue(
        &self,
        g: &Patches,
        stop: (usize, &Self::Scalars),
        y: &Self::Vector,
        given: (&Self::Vector, &Self::Mat),
        codes: &mut Self::Vector,
    ) -> Result<()>;
}

super::methods::methods! {
    uwt_sense_pdhg, uwt_sense_admm, shearlet_sense_pdhg, shearlet_sense_admm, dlmri,
}
