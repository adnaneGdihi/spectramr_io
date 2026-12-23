//! Iterative algorithms, each ONE generic function over [`Space`](super::space::Space), an operator
//! and a regulariser. Nothing here knows which backend runs.
//!
//! A lane adds an algorithm as one file here plus its `mod` line. The file takes its buffers from
//! the space before the loop, drives stopping through [`stop::Gate`] and keeps the solution in the
//! caller's `x`.
//!
//! An algorithm is a state: `start`, then `advance(n)` as often as wanted, and a run is
//! `start` and `advance(max_iter)`. The state owns its vectors and borrows neither the space nor
//! the operator, so between two calls its iterate can be read or replaced, and on CUDA a later
//! call may bring a new space over the same workspace. Where a prox may come from outside (a
//! denoiser), `advance` is also offered as its two halves, as [`fista::Fista::gradient`] and
//! [`fista::Fista::accept`].

use super::reg::Pair;

/// What an algorithm can do with a regulariser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Takes {
    /// None at all.
    Nothing,
    /// A quadratic, through its gradient (CG, LSQR).
    Quadratic,
    /// A closed-form prox of the whole `g(G x)` (FISTA, POGM).
    ExactProx,
    /// Any `G`, through the dual or a split (PDHG, ADMM, Condat-Vu).
    AnyPair,
    /// Its own list of maps (POCS), which no pair describes.
    Maps,
}

/// An algorithm as a method declares it; each file here holds its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Algorithm {
    pub name: &'static str,
    pub takes: Takes,
}

impl Algorithm {
    /// One application of an operator, no iteration.
    pub const ADJOINT: Algorithm = Algorithm {
        name: "adjoint",
        takes: Takes::Nothing,
    };

    pub const fn accepts(&self, r: &Pair) -> bool {
        match self.takes {
            Takes::Nothing | Takes::Maps => false,
            Takes::Quadratic => r.quadratic,
            Takes::ExactProx => r.exact_prox,
            Takes::AnyPair => true,
        }
    }
}

pub mod cg;
pub mod fista;
pub mod irgnm;
pub mod power;
pub mod stop;
