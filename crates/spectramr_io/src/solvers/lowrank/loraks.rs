//! `loraks`: Cadzow iteration on the LORAKS `S` matrix, which holds the k-space and its mirrored
//! conjugate and so uses the smooth phase of the image ([`super::mirror`]). The LORAKS `C` matrix
//! with a square window over all coils is the matrix of `sake`.

use super::Ops;
use super::dense::{Hankel, Keep};
use super::project::Project;
use super::ritz::Start;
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
          the real rank of S. The mirror is taken about each item's largest measured sample \
          (mirror_centre_row, mirror_centre_column), whose 8 neighbours must be measured. \
          A sample whose \
          mirror falls off the grid gets no phase constraint (unpartnered_share). Non-convex, so it \
          never reports converged. For the C matrix use sake.",
    citation: "Haldar, IEEE Trans Med Imaging 33:668 (2014); Haldar and Zhuo, Magn Reson Med \
               75:1499 (2016)",
    params: &[CHOICE, KERNEL, EIGEN],
    quality: &[super::mirror::UNPARTNERED],
    refuse,
    ..sake::META
};

fn setup(s: (usize, usize, usize), p: &Params) -> Result<(Hankel, Keep)> {
    let g = sake::hankel("loraks", s, p)?;
    Ok((g, sake::keep("loraks", p, &g.mirrored())?))
}

fn refuse(s: &Shape, p: &Params) -> Result<()> {
    let grid = s.coils.grid;
    setup((s.coils.coils, grid.h, grid.w), p).map(|_| ())
}

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let (c, grid) = (i.coils, i.coils.grid);
    let (g, keep) = setup((c.coils, grid.h, grid.w), p)?;
    let start = (p.text("eigen")? == "full", Start::Full);
    let mut lift = Project::new(s, g, keep, start, true)?;
    lift.mirror_about(s, ("loraks", &i), i.y.kspace()?, rec)?;
    sake::iterate(s, &i, p, lift, &mut out[0], rec, true)
}
