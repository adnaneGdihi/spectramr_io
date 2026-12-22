//! The device half of `solvers/nonlinear`: its backend operations and their kernel module, one
//! `static MODULE` over `common.cuh` and the lane's own `.cu`, launched by `CudaSpace::run_in` and
//! `CudaSpace::reduce_in`.

use super::CudaSpace;
use crate::solvers::nonlinear::Ops;

impl Ops for CudaSpace {}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[];
