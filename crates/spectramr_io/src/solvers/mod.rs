//! Gradient-free reconstruction: named methods composed of an algorithm, a linear operator and a
//! regulariser, each written once over a vector backend ([`space::Space`]) and so the same on the
//! host ([`space_cpu`]) and on CUDA (`backend/cuda/solvers`).
//!
//! The objective is `1/2 ||A x - y||^2 + R(x)` per item, complex64 vectors, float64 sums and
//! scalars. Every scalar is per item, so an item's result does not depend on its batch.
//!
//! # Layout
//! A vector is `(items, n)`. An item's image is `(frames, sets, h, w)` and its data
//! `(frames, coils, h, w)`: `items` are separate problems, `frames` (time, contrast) one problem.
//! `frames` is the product of the axes a method solves together, named in its row's `coupled`
//! (echo, flip angle, frame, b-value, velocity encoding, ...; any number of them): Python passes the
//! last leading dims there and every other one as items. A per-image method couples none and has
//! `frames = 1`. The mask, the weights and the maps are each shared over the frames or given per
//! frame. No trait changes for a coupled method; a third spatial axis (`slice`) is one of them too.
//!
//! A row lists its `outputs`, several if need be and float32 where it says so, and the `arrays` it
//! reads beyond k-space, mask and maps.
//!
//! # Lanes
//! The parts in `algo/`, `ops/`, `reg/` and `methods/` are the foundation. Each further lane
//! ([`kspace`], [`splitting`], [`lowrank`], [`noncart`], [`nonlinear`], [`signal`], [`field`],
//! [`fit`], [`dynamic`], [`qmri`], [`sparsity`], [`contrast`]) owns one directory here and
//! one file in `backend/cuda/solvers/`, so two lanes edit no file in common except those of the
//! last rows below.
//!
//! | part | where, in `solvers/<lane>/` |
//! |---|---|
//! | operator | a file with a type implementing [`ops::Operator`] |
//! | regulariser | a file with [`reg::Prox`] when the prox of `g(G x)` is closed-form, [`reg::Split`] when only that of `g` is, or both, and its [`reg::Pair`] |
//! | algorithm | a file with its [`algo::Algorithm`] and a state with `start` and `advance`, stopping by [`algo::stop::Gate`] |
//! | method | a file with `META` and `run`, and its name in the lane's `methods!` |
//! | requirement on the mask | a [`meta::QualityReq`] beside the method |
//! | backend operation | a method of the lane's `Ops`, for `CpuSpace` there and for `CudaSpace` in `backend/cuda/solvers/<lane>.rs`, whose kernels are the lane's own module, listed in its `MODULES` |
//! | precision row | `PRECISION` in `backend/cuda/solvers/<lane>.rs` |
//!
//! A method whose prox is the caller's denoiser runs in steps and has its own list, [`denoised`].
//!
//! | shared, append only | when |
//! |---|---|
//! | `backend/cuda/cubins.txt` | a kernel changed: bless it |
//! | [`methods::Inputs`], `run_cpu.rs`, `backend/cuda/solvers/run.rs`, `py/solvers.rs`, `solvers/call.py` | data off the grid (samples of a trajectory) |
//! | [`space::Op`] and `sv_map` in `vec.cu` | a new scalar operation |
//!
//! Python, the coverage table and the bindings need no edit for a new method: they read the
//! registry.
//!
//! # Rules of a method
//! It takes every buffer before its loop (the CUDA workspace is measured by running the method on a
//! space where only allocation happens), never branches on a value it computed (`space.read` is for
//! an early exit), and reports through [`methods::Record`]. An algorithm ends an item as converged
//! only through [`algo::stop::Gate::judge`] or [`algo::stop::Gate::round`], with a residual of its
//! iterate. An item with all-zero data or maps is [`methods::run`]'s to report.
pub mod algo;
pub mod check;
pub mod contrast;
mod cpu_loops;
pub mod denoised;
pub mod dynamic;
pub mod field;
pub mod fit;
mod forest;
pub mod gfactor;
pub mod krylov;
pub mod kspace;
pub mod lowrank;
pub mod measure;
pub mod meta;
mod meta_inputs;
pub mod methods;
pub mod noncart;
pub mod nonlinear;
pub mod ops;
pub mod params;
pub mod priors;
pub mod qmri;
pub mod reg;
pub mod run_cpu;
pub mod signal;
pub mod space;
pub mod space_cpu;
pub mod sparsity;
pub mod splitting;
mod types;

/// A space with every lane's operations: what a method runs on.
pub trait Backend:
    kspace::Ops
    + splitting::Ops
    + lowrank::Ops
    + noncart::Ops
    + nonlinear::Ops
    + signal::Ops
    + contrast::Ops
    + field::Ops
    + field::Regions
    + fit::Ops
    + dynamic::Ops
    + fit::Search
    + fit::lcm::Mixtures
    + qmri::Ops
    + qmri::Maps
    + qmri::Bssfp
    + krylov::bands::Bands
    + qmri::Smooth
    + sparsity::Ops
{
}

impl<S> Backend for S where
    S: kspace::Ops
        + splitting::Ops
        + lowrank::Ops
        + noncart::Ops
        + nonlinear::Ops
        + signal::Ops
        + contrast::Ops
        + field::Ops
        + field::Regions
        + fit::Ops
        + dynamic::Ops
        + fit::Search
        + fit::lcm::Mixtures
        + qmri::Ops
        + qmri::Maps
        + qmri::Bssfp
        + krylov::bands::Bands
        + qmri::Smooth
        + sparsity::Ops
{
}

#[cfg(test)]
mod tests;
