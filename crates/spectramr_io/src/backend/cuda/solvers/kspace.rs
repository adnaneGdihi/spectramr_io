//! The device half of `solvers/kspace`: its backend operations over `kspace.cu`. The Gram matrix,
//! the solves and the weights stay on the device.

use super::{Arg, CudaSpace, DevVector, Module, u};
use crate::backend::cuda::runtime::common::BLOCK;
use crate::backend::cuda::runtime::cublas;
use crate::core::error::Result;
use crate::solvers::kspace::Ops;
use crate::solvers::kspace::calib::{Calib, Systems, Uploaded};
use crate::solvers::space::Space;
use std::ops::Range;

pub(crate) static MODULE: Module = Module {
    name: "solvers_kspace.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("kspace.cu")
    ),
    kernels: &[
        "kc_windows",
        "kc_ridge",
        "kc_gather",
        "kc_place",
        "kc_scatter",
    ],
};

/// The scratch of one launch of `kc_ridge` at most; the solves beyond it run in further launches.
const SCRATCH_BYTES: usize = 256 << 20;

/// u32 values at `ptr`.
pub struct DevIndices {
    ptr: u64,
    len: usize,
}

/// Complex128 values at `ptr`.
pub struct DevWide {
    ptr: u64,
    len: usize,
}

impl CudaSpace {
    fn wide_of(&self, len: usize) -> Result<DevWide> {
        Ok(DevWide {
            ptr: self.take(16 * len)?,
            len,
        })
    }
}

/// Matrices of `n` unknowns and `nt` targets one launch holds.
fn batch(n: usize, nt: usize, matrices: usize) -> usize {
    (SCRATCH_BYTES / (16 * n * (n + nt)).max(1)).clamp(1, matrices.max(1))
}

fn holds(what: &str, have: usize, need: usize) -> Result<()> {
    super::same(what, have.min(need), need)
}

impl Ops for CudaSpace {
    type Indices = DevIndices;
    type Wide = DevWide;

    fn indices(&self, values: &[u32]) -> Result<DevIndices> {
        let ptr = self.take(4 * values.len())?;
        if let Some(l) = &self.l {
            l.upload(ptr, values)?;
        }
        Ok(DevIndices {
            ptr,
            len: values.len(),
        })
    }

    fn wide(&self, n: usize) -> Result<DevWide> {
        self.wide_of(self.items() * n)
    }

    fn solve_scratch(&self, sys: &Systems) -> Result<DevWide> {
        let (n, nt) = (sys.largest(), sys.nt);
        self.wide_of(batch(n, nt, sys.count() * self.items()) * n * (n + nt))
    }

    /// The windows of every item, then the work area of cuBLAS.
    fn gram_scratch(&self, c: &Calib) -> Result<DevWide> {
        self.wide_of(self.items() * c.unknowns() * c.equations() + cublas::WORK_BYTES / 16)
    }

    fn calib_gram(
        &self,
        c: &Calib,
        items: Range<usize>,
        y: &DevVector,
        scratch: &mut DevWide,
        gram: &mut DevWide,
    ) -> Result<()> {
        let (un, hw, rows) = (c.unknowns(), c.plane.0 * c.plane.1, c.equations());
        holds("coil data", y.len, self.items() * c.coils * hw)?;
        holds("gram", gram.len, self.items() * un * un)?;
        let windows = self.items() * un * rows;
        holds(
            "gram scratch",
            scratch.len,
            windows + cublas::WORK_BYTES / 16,
        )?;
        let across = c.block.width - c.window.1 + 1;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(scratch.ptr),
            u(c.coils),
            u(c.window.1),
            u(un),
            Arg::L(hw as u64),
            u(c.plane.1),
            u(c.block.top),
            u(c.block.left),
            u(across),
            u(rows),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_windows", (un * rows, items.len()), &mut a)?;
        let Some(l) = &self.l else {
            return Ok(());
        };
        let work = scratch.ptr + 16 * windows as u64;
        for (k, item) in items.enumerate() {
            let a = scratch.ptr + (16 * k * un * rows) as u64;
            let g = gram.ptr + (16 * item * un * un) as u64;
            cublas::zgram(l, self.ordinal, (un, rows), a, g, work)?;
        }
        Ok(())
    }

    fn ridge_solve(
        &self,
        (sys, ids): (&Systems, &Uploaded<DevIndices>),
        (un, lam): (usize, f64),
        items: Range<usize>,
        gram: &DevWide,
        scratch: &mut DevWide,
        weights: &mut DevVector,
    ) -> Result<()> {
        let (n, nt, per) = (sys.largest(), sys.nt, sys.weights());
        holds("gram", gram.len, self.items() * un * un)?;
        holds("weights", weights.len, self.items() * per)?;
        let matrices = sys.count() * items.len();
        let each = batch(n, nt, sys.count() * self.items());
        holds("solve scratch", scratch.len, each * n * (n + nt))?;
        for done in (0..matrices).step_by(each) {
            let now = each.min(matrices - done);
            let mut a = [
                Arg::P(gram.ptr),
                Arg::P(ids.start.ptr),
                Arg::P(ids.sources.ptr),
                Arg::P(ids.targets.ptr),
                u(un),
                u(nt),
                u(n),
                Arg::D(lam),
                Arg::P(weights.ptr),
                Arg::L(per as u64),
                u(items.start),
                u(sys.count()),
                u(done),
                Arg::P(scratch.ptr),
            ];
            self.run_in(&MODULE, "kc_ridge", (now * BLOCK as usize, 1), &mut a)?;
        }
        Ok(())
    }

    /// The values of every item, then the work area of cuBLAS.
    fn apply_scratch(&self, samples: usize) -> Result<DevVector> {
        let len = self.items() * samples + cublas::WORK_BYTES / 8;
        Ok(DevVector::at(self.take(8 * len)?, len))
    }

    fn interpolate(
        &self,
        (coils, hw): (usize, usize),
        (offsets, taps): (&DevIndices, usize),
        (points, count): (&DevIndices, usize),
        (weights, at): (&DevVector, usize),
        items: Range<usize>,
        y: &DevVector,
        scratch: &mut DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        holds("taps", offsets.len, taps)?;
        holds("points", points.len, count)?;
        holds("coil data", y.len.min(out.len), self.items() * coils * hw)?;
        let (per, n) = (self.per_item(weights.len)?, taps * coils);
        holds("weights", per, at + n * coils)?;
        let sources = self.items() * n * count;
        let all = self.items() * (n + coils) * count;
        holds("apply scratch", scratch.len, all + cublas::WORK_BYTES / 8)?;
        let result = scratch.ptr + 8 * sources as u64;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(offsets.ptr),
            u(taps),
            Arg::P(points.ptr),
            u(count),
            u(coils),
            Arg::L(hw as u64),
            Arg::P(scratch.ptr),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_gather", (n * count, items.len()), &mut a)?;
        if let Some(l) = &self.l {
            let work = scratch.ptr + 8 * all as u64;
            for (k, item) in items.clone().enumerate() {
                cublas::cgemm(
                    l,
                    self.ordinal,
                    (count, coils, n),
                    (scratch.ptr + (8 * k * n * count) as u64, count),
                    (weights.ptr + (8 * (item * per + at)) as u64, n),
                    (result + (8 * k * coils * count) as u64, count),
                    work,
                )?;
            }
        }
        let mut a = [
            Arg::P(result),
            Arg::P(points.ptr),
            u(count),
            u(coils),
            Arg::L(hw as u64),
            Arg::P(out.ptr),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_place", (count * coils, items.len()), &mut a)
    }

    fn scatter(
        &self,
        (sys, ids): (&Systems, &Uploaded<DevIndices>),
        (coils, hw, centre): (usize, usize, usize),
        positions: &DevIndices,
        items: Range<usize>,
        weights: &DevVector,
        kernels: &mut DevVector,
    ) -> Result<()> {
        let (total, per) = (sys.sources.len(), sys.weights());
        holds("weights", weights.len, self.items() * per)?;
        holds("kernels", kernels.len, self.items() * coils * coils * hw)?;
        if let Some(l) = &self.l {
            let one = 8 * coils * coils * hw;
            l.zero(kernels.ptr + (items.start * one) as u64, items.len() * one)?;
        }
        let mut a = [
            Arg::P(weights.ptr),
            Arg::L(per as u64),
            Arg::P(ids.start.ptr),
            Arg::P(ids.sources.ptr),
            u(total),
            u(coils),
            Arg::L(hw as u64),
            u(centre),
            Arg::P(positions.ptr),
            Arg::P(kernels.ptr),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_scatter", (total + coils, items.len()), &mut a)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[
    (
        "solver:grappa",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_kspace.py",
    ),
    (
        "solver:spirit",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_kspace.py",
    ),
];
