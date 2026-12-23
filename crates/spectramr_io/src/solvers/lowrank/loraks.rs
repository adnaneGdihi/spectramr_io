//! `loraks`: Cadzow iteration on the LORAKS `S` matrix, which holds the k-space and its mirrored
//! conjugate and so uses the smooth phase of the image ([`super::mirror`]). The LORAKS `C` matrix
//! with a square window over all coils is the matrix of `sake`.

use super::Ops;
use super::project::Project;
use super::sake::{self, CHOICE, EIGEN, KERNEL};
use crate::core::error::Result;
use crate::solvers::check::Shape;
use crate::solvers::meta::*;
use crate::solvers::methods::{Inputs, Record};
use crate::solvers::params::Params;

pub static META: SolverMeta = SolverMeta {
    name: "loraks",
    doc: "Calibrationless completion with the LORAKS S matrix of all coils (P-LORAKS): \
          neighbourhoods of the k-space and of its mirrored conjugate have low rank. rank counts \
          the real rank of S. Non-convex, so it never reports converged. For the C matrix use sake.",
    citation: "Haldar, IEEE Trans Med Imaging 33:668 (2014); Haldar and Zhuo, Magn Reson Med \
               75:1499 (2016)",
    params: &[CHOICE, KERNEL, EIGEN],
    refuse,
    ..sake::META
};

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let grid = s.coils.grid;
    let g = sake::hankel("loraks", (s.coils.coils, grid.h, grid.w), p)?;
    let mirrored = super::dense::Hankel {
        coils: 2 * g.coils,
        ..g
    };
    sake::keep("loraks", p, &mirrored).map(|_| ())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (c, grid) = (i.coils, i.coils.grid);
    let g = sake::hankel("loraks", (c.coils, grid.h, grid.w), p)?;
    let mirrored = super::dense::Hankel {
        coils: 2 * g.coils,
        ..g
    };
    let keep = sake::keep("loraks", p, &mirrored)?;
    let lift = Project::new(s, g, keep, p.text("eigen")? == "full", true)?;
    sake::iterate(s, &i, p, lift, &mut out[0], rec, true)
}
