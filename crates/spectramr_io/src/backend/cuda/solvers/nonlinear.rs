//! The device half of `solvers/nonlinear`: its backend operations and their kernel module.

use super::{Arg, CudaSpace, DevScalars, DevVector, Module, same, u};
#[cfg(test)]
use crate::backend::cuda::precision_tests::Class::RelPeak;
use crate::core::error::Result;
use crate::solvers::nonlinear::Ops;

pub(super) static NONLINEAR: Module = Module {
    name: "solvers_nonlinear.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("nonlinear.cu")
    ),
    kernels: &[
        "nl_part",
        "nl_rss",
        "nl_conj",
        "nl_keep",
        "nl_dots",
        "nl_remove",
    ],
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

    fn conj(&self, x: &DevVector, y: &mut DevVector) -> Result<()> {
        same("conj", x.len, y.len)?;
        let n = x.len;
        let mut a = [Arg::P(x.ptr), Arg::P(y.ptr), Arg::L(n as u64)];
        self.run_in(&NONLINEAR, "nl_conj", (n, 1), &mut a)
    }

    fn keep(
        &self,
        r: &DevVector,
        size2: &DevScalars,
        (basis, slot): (&mut DevVector, usize),
    ) -> Result<()> {
        let (n, each) = (self.per_item(r.len)?, self.per_item(basis.len)?);
        same("keep", ((slot + 1) * n).max(each), each)?;
        let mut a = [
            Arg::P(r.ptr),
            Arg::P(size2.ptr),
            Arg::P(basis.ptr),
            Arg::L(each as u64),
            Arg::L(slot as u64),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&NONLINEAR, "nl_keep", (n, self.items), &mut a)
    }

    fn remove(
        &self,
        (basis, k): (&DevVector, usize),
        active: &DevScalars,
        r: &mut DevVector,
        coef: &mut DevVector,
    ) -> Result<()> {
        let (n, each) = (self.per_item(r.len)?, self.per_item(basis.len)?);
        same("remove", (k * n).max(each), each)?;
        if k == 0 {
            return Ok(());
        }
        let args = [
            Arg::P(basis.ptr),
            Arg::P(r.ptr),
            Arg::L(each as u64),
            Arg::L(n as u64),
            u(k),
            u(self.items),
        ];
        // `items * k` blocks of the first kernel, each with a real and an imaginary sum.
        let sums = 2 * k * self.items;
        let out = DevScalars::at(coef.ptr);
        self.reduce_groups(
            (&NONLINEAR, "nl_dots"),
            n,
            (k * self.items, sums),
            &args,
            false,
            &out,
        )?;
        let mut a = [
            Arg::P(basis.ptr),
            Arg::P(coef.ptr),
            Arg::P(active.ptr),
            Arg::P(r.ptr),
            Arg::L(each as u64),
            Arg::L(n as u64),
            u(k),
            u(self.items),
        ];
        self.run_in(&NONLINEAR, "nl_remove", (n, self.items), &mut a)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&NONLINEAR];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[
    ("solver:nlinv", RelPeak(5e-5), "test_solvers_nonlinear.py"),
    (
        "solver:nlinv_temporal",
        RelPeak(5e-5),
        "test_solvers_nonlinear.py",
    ),
    ("solver:jsense", RelPeak(1e-3), "test_solvers_nonlinear.py"),
    ("solver:enlive", RelPeak(1e-4), "test_solvers_nonlinear.py"),
];
