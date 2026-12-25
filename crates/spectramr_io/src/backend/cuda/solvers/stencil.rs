//! The device half of `solvers/kspace/stencil` over `stencil.cu`; the products of the windows are
//! cuBLAS.

use super::kspace::{DevIndices, DevWide, holds};
use super::{Arg, CudaSpace, DevScalars, DevVector, Module, coef, u};
use crate::backend::cuda::runtime::cublas;
use crate::core::error::Result;
use crate::solvers::kspace::calib::{Systems, Uploaded};
use crate::solvers::kspace::stencil::{Factor, Ops};
use crate::solvers::space::{Coef, Space};
use std::ops::Range;

pub(super) static MODULE: Module = Module {
    name: "solvers_stencil.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("stencil.cu")
    ),
    kernels: &[
        "st_windows",
        "st_fill",
        "st_cross",
        "st_lags",
        "st_compose",
        "st_products",
    ],
};

fn long(v: usize) -> Arg {
    Arg::L(v as u64)
}

impl Ops for CudaSpace {
    /// The windows of one item, then the work area of cuBLAS.
    fn stencil_scratch(&self, entries: usize) -> Result<DevWide> {
        self.wide_of(entries + cublas::WORK_BYTES / 16)
    }

    fn stencil_gram(
        &self,
        (origins, rows): (&DevIndices, usize),
        (columns, un): (&DevIndices, usize),
        items: Range<usize>,
        y: &DevVector,
        scratch: &mut DevWide,
        gram: &mut DevWide,
    ) -> Result<()> {
        let n = self.per_item(y.len)?;
        holds("origins", origins.len, rows)?;
        holds("columns", columns.len, un)?;
        holds("gram", gram.len, self.items() * un * un)?;
        let entries = un * rows;
        holds(
            "gram scratch",
            scratch.len,
            entries + cublas::WORK_BYTES / 16,
        )?;
        for item in items {
            let mut a = [
                Arg::P(y.ptr + (8 * item * n) as u64),
                Arg::P(origins.ptr),
                u(rows),
                Arg::P(columns.ptr),
                u(un),
                Arg::P(scratch.ptr),
            ];
            self.run_in(&MODULE, "st_windows", (entries, 1), &mut a)?;
            if let Some(l) = &self.l {
                let g = gram.ptr + (16 * item * un * un) as u64;
                let work = scratch.ptr + (16 * entries) as u64;
                cublas::zgram(l, self.ordinal, (un, rows), scratch.ptr, g, work)?;
            }
        }
        Ok(())
    }

    fn stencil_fill(
        &self,
        (sys, ids): (&Systems, &Uploaded<DevIndices>),
        columns: &DevIndices,
        (points, which, count): (&DevIndices, &DevIndices, usize),
        outs: &DevIndices,
        items: Range<usize>,
        y: &DevVector,
        weights: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let per = self.per_item(weights.len)?;
        holds("points", points.len.min(which.len), count)?;
        holds("targets", outs.len, sys.nt)?;
        holds("weights", per, sys.weights())?;
        let mut a = [
            Arg::P(y.ptr),
            long(self.per_item(y.len)?),
            Arg::P(weights.ptr),
            long(per),
            Arg::P(ids.start.ptr),
            Arg::P(ids.sources.ptr),
            Arg::P(columns.ptr),
            Arg::P(points.ptr),
            Arg::P(which.ptr),
            u(count),
            Arg::P(outs.ptr),
            u(sys.nt),
            Arg::P(out.ptr),
            long(self.per_item(out.len)?),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "st_fill", (count * sys.nt, items.len()), &mut a)
    }

    fn coil_products(
        &self,
        (coils, k): (usize, usize),
        (maps, leads): (&DevVector, usize),
        out: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(out.len)?;
        let hw = n / (coils + 1);
        holds("maps", maps.len, leads * coils * hw)?;
        let mut a = [
            Arg::P(maps.ptr),
            u(leads),
            u(coils),
            u(k),
            long(hw),
            Arg::P(out.ptr),
            u(self.items()),
        ];
        self.run_in(&MODULE, "st_cross", (n, self.items()), &mut a)
    }

    fn lag_gram(
        &self,
        (channels, k, taps): (usize, usize, usize),
        lags: &DevIndices,
        cross: &DevVector,
        gram: &mut DevWide,
    ) -> Result<()> {
        let un = channels * taps;
        holds("lags", lags.len, taps * taps)?;
        holds("gram", gram.len, self.items() * un * un)?;
        let mut a = [
            Arg::P(cross.ptr),
            Arg::P(lags.ptr),
            u(channels),
            u(k),
            u(taps),
            long(self.per_item(cross.len)? / channels),
            Arg::P(gram.ptr),
            u(self.items()),
        ];
        self.run_in(&MODULE, "st_lags", (un * taps, self.items()), &mut a)
    }

    fn compose(
        &self,
        (coils, centre): (usize, usize),
        given: Option<&DevVector>,
        y: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let n = self.per_item(y.len)?;
        let hw = n / coils;
        holds("composite", out.len, self.items() * (n + hw))?;
        if let Some(v) = given {
            holds("composite weights", v.len, self.items() * coils)?;
        }
        let mut a = [
            Arg::P(y.ptr),
            u(coils),
            long(hw),
            u(centre),
            Arg::P(given.map_or(0, |v| v.ptr)),
            Arg::P(out.ptr),
            u(self.items()),
        ];
        self.run_in(&MODULE, "st_compose", (n + hw, self.items()), &mut a)
    }

    fn products(
        &self,
        (coils, hw): (usize, usize),
        f: Factor,
        k: Coef<DevScalars>,
        y: &DevVector,
        at: usize,
        out: &mut DevVector,
    ) -> Result<()> {
        let per = self.per_item(out.len)?;
        holds("coil data", y.len, self.items() * coils * hw)?;
        holds("product channels", per, (at + coils) * hw)?;
        let (run, ahead) = match f {
            Factor::Nothing => (0, 0),
            Factor::Ahead { ahead, run } => (run, ahead),
        };
        let [s, k] = coef(k);
        let mut a = [
            Arg::P(y.ptr),
            u(coils),
            long(hw),
            long(run),
            long(ahead),
            s,
            k,
            u(at),
            Arg::P(out.ptr),
            long(per),
            u(self.items()),
        ];
        self.run_in(&MODULE, "st_products", (coils * hw, self.items()), &mut a)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&Module] = &[&MODULE];

/// How close each method over these kernels is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    &[
        ("solver:pars", RelPeak(1e-4), "test_solvers_pars.py"),
        ("solver:pils", RelPeak(1e-5), "test_solvers_pils.py"),
        ("solver:smash", RelPeak(1e-4), "test_solvers_smash.py"),
        ("solver:unfold", RelPeak(1e-5), "test_solvers_unfold.py"),
    ]
};
