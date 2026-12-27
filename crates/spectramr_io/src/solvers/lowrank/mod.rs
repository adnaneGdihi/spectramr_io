//! Lane: low-rank and multi-frame regularisers and structured low-rank k-space.
//!
//! A coupled method reads an item's vector as `(frames, h, w)` and solves every frame together.
//! The backend operations are [`Ops`]: singular value thresholding of blocks of the Casorati
//! matrix (pixels by frames) and matrices applied along the frame axis, here for the host
//! (`host.rs`) and in `backend/cuda/solvers/lowrank.rs` for CUDA.

use crate::core::error::Result;

pub mod dense;
mod dense_host;
pub(in crate::solvers) mod hankel_host;
mod host;
pub(in crate::solvers) mod hsvd;
mod mirror;
mod mp;
mod mppca;
pub(in crate::solvers) use dense_host::{HostMat, HostReals};
#[cfg(feature = "cuda")]
pub(crate) use mirror::Centre;
pub(crate) use mirror::{Around, Mirror, UNPARTNERED, centres, opposite, report};
mod project;
pub(in crate::solvers) mod reg;
mod ritz;
pub mod tiles;

use tiles::Tiling;

/// The frames a coupled solve takes: the CUDA eigendecomposition of the `frames x frames` Gram
/// goes to 32, and both backends refuse the same calls.
pub const MAX_FRAMES: usize = 32;

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Mirror {
    /// Complex64 elements per item that [`Ops::svt`] and [`Ops::block_nuclear`] need as `work`.
    fn svt_work(&self, tiles: &Tiling) -> usize;
    /// `out` = `||B^H B - I||_F` of the `(e, k)` row-major basis `B`, the same for every item.
    fn departure(
        &self,
        basis: &Self::Vector,
        shape: (usize, usize),
        out: &Self::Scalars,
    ) -> Result<()>;
    /// Every block `M` of `x` becomes `U max(S - t, 0) V^H` of its SVD `U S V^H`, `t` per item.
    /// `work` holds [`Tiling::work`] elements per item and is overwritten.
    fn svt(
        &self,
        tiles: &Tiling,
        t: &Self::Scalars,
        work: &mut Self::Vector,
        x: &mut Self::Vector,
    ) -> Result<()>;
    /// Every block of `x` loses its components below the Marchenko-Pastur edge; its noise sigma
    /// and rank are added to its pixels of the two `(h, w)` maps. `work` as in [`Ops::svt`].
    fn mppca(
        &self,
        tiles: &Tiling,
        work: &mut Self::Vector,
        x: &mut Self::Vector,
        maps: (&mut Self::Vector, &mut Self::Vector),
    ) -> Result<()>;
    /// `out` = the sum of the singular values of every block of `x`; `work` as in [`Ops::svt`].
    fn block_nuclear(
        &self,
        tiles: &Tiling,
        work: &mut Self::Vector,
        x: &Self::Vector,
        out: &Self::Scalars,
    ) -> Result<()>;
    /// `y = M x` along the frame axis of every pixel: `x` holds `cols` planes of `plane` per item,
    /// `y` `rows`, and `m` is `(rows, cols)` complex numbers as float32 pairs.
    fn mix_frames(
        &self,
        m: &Self::Weights,
        shape: (usize, usize),
        plane: (usize, usize),
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Ops::mix_frames`] with a matrix held as complex values, one for all items or one each;
    /// with `adjoint` it is the conjugate transpose of the stored `(cols, rows)` one.
    fn mix_basis(
        &self,
        m: &Self::Vector,
        shape: (usize, usize),
        adjoint: bool,
        plane: (usize, usize),
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
}

/// Whether `got` elements are one matrix of `each` for every item, not one for all.
pub fn own_matrix(got: usize, each: usize, items: usize) -> Result<bool> {
    if got != each {
        shared::same("mix matrices", got, items * each)?;
    }
    Ok(got != each)
}

mod cadzow;
mod clear;
mod l_plus_s;
mod llr;
mod loraks;
mod mussels;
mod nuclear;
mod sake;
pub(super) mod shared;
mod subspace;
pub(super) mod temporal;
mod temporal_fft;

super::methods::methods! {nuclear, llr, subspace, temporal_fft, l_plus_s, sake, loraks, cadzow, mussels, clear, mppca, hsvd}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ritz;
