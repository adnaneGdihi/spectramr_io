//! `l1_image_nufft`: `l1_image` on `SenseNufft`.

use super::super::meta::*;
use super::super::methods::sparse::{OPTIONS, STOP, Start, WEIGHT, solve_on};
use super::super::methods::{Inputs, Record};
use super::super::params::Params;
use super::super::reg::l1::{self, L1};
use super::sense_nufft::SenseNufft;
use super::{NUFFT, Ops, off_grid, refuse_trajectory};
use crate::core::error::Result;

pub static META: SolverMeta = SolverMeta {
    name: "l1_image_nufft",
    doc: "Non-Cartesian SENSE with a sparse image: argmin 1/2 ||W^(1/2) (N S x - y)||^2 + \
          lam ||x||_1. The step comes from power iteration.",
    citation: "Lustig et al., Magn Reson Med 58:1182 (2007); Beck and Teboulle, SIAM J Imaging \
               Sci 2:183 (2009)",
    regularisers: &[l1::PAIR],
    optional: &[Input::Weights, Input::InitialImage],
    params: &[WEIGHT, OPTIONS, STOP],
    refuse: |s, _| refuse_trajectory("l1_image_nufft", s),
    ..NUFFT
};

pub fn run<S: Ops>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let off = off_grid(META.name, &i.arrays)?;
    let g = i.coils.grid;
    let mut a = SenseNufft::new(s, i.coils, i.maps, &off, i.mask, true)?;
    let from = Start {
        y: i.y,
        x_init: i.x_init,
        plane: (g.h, g.w),
    };
    solve_on(s, &mut a, from, p, &mut out[0], rec, |s, lam| {
        L1::new(s, lam, (g.h, g.w), g.n())
    })
}
