//! The device half of `solvers/nonlinear`: its backend operations and their kernel module.

use super::{Arg, CudaSpace, DevVector, Module, same, u};
#[cfg(test)]
use crate::backend::cuda::precision_tests::Class::RelPeak;
use crate::core::error::Result;
use crate::solvers::nonlinear::Ops;

static NONLINEAR: Module = Module {
    name: "solvers_nonlinear.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("nonlinear.cu")
    ),
    kernels: &["nl_part", "nl_rss", "nl_turn"],
};

impl Ops for CudaSpace {
    fn part(
        &self,
        (x, from): (&DevVector, usize),
        (y, to): (&mut DevVector, usize),
        len: usize,
    ) -> Result<()> {
        let (nx, ny) = (self.per_item(x.len)?, self.per_item(y.len)?);
        same("part", (from + len).max(nx), nx)?;
        same("part", (to + len).max(ny), ny)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(y.ptr),
            Arg::L(nx as u64),
            Arg::L(from as u64),
            Arg::L(ny as u64),
            Arg::L(to as u64),
            Arg::L(len as u64),
            u(self.items),
        ];
        self.run_in(&NONLINEAR, "nl_part", (len, self.items), &mut a)
    }

    fn rss(&self, p: &DevVector, divide: bool, x: &mut DevVector) -> Result<()> {
        let (hw, n) = (self.per_item(p.len)?, self.per_item(x.len)?);
        let mut a = [
            Arg::P(p.ptr),
            Arg::P(x.ptr),
            Arg::L(hw as u64),
            Arg::U(divide.into()),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&NONLINEAR, "nl_rss", (n, self.items), &mut a)
    }

    fn turn(&self, conj: bool, x: &DevVector, y: &mut DevVector) -> Result<()> {
        same("turn", x.len, y.len)?;
        let n = x.len;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(y.ptr),
            Arg::U(conj.into()),
            Arg::L(n as u64),
        ];
        self.run_in(&NONLINEAR, "nl_turn", (n, 1), &mut a)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&NONLINEAR];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[
    ("solver:enlive", RelPeak(5e-3), "test_solvers_nonlinear.py"),
    ("solver:nlinv", RelPeak(5e-3), "test_solvers_nonlinear.py"),
];
