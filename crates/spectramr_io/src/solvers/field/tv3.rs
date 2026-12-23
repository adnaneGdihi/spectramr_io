//! The forward differences of a volume along its three axes, periodic, and the pair of the total
//! variation `lam sum sqrt(|D_z x|^2 + |D_y x|^2 + |D_x x|^2)` in index units.

use super::{Dims, voxels};
use crate::core::error::Result;
use crate::solvers::Backend;
use crate::solvers::reg::Pair;
use crate::solvers::splitting::{Along, Stencil};

pub const PAIR: Pair = Pair {
    g: "l21_or_l1",
    transform: "finite_differences",
    exact_prox: false,
    quadratic: false,
};

/// `y[cy] = D_axis x[cx]` (or `+=` with `add`), or `D^H`, on blocks of one volume per item.
pub fn difference<S: Backend>(
    s: &S,
    d: Dims,
    (axis, adjoint): (usize, bool),
    add: bool,
    x: (&S::Vector, usize),
    y: (&mut S::Vector, usize),
) -> Result<()> {
    // Depth is the row axis of the volume seen as planes of `(d, h w)`.
    let (plane, along) = match axis {
        0 => ((d[0], d[1] * d[2]), Along::H),
        1 => ((d[1], d[2]), Along::H),
        _ => ((d[1], d[2]), Along::W),
    };
    let op = Stencil {
        along,
        adjoint,
        neumann: false,
    };
    s.stencil(plane, voxels(d), op, (1.0, add), x, y)
}
