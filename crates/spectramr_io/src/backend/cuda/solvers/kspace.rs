//! The device half of `solvers/kspace`: its backend operations over `kspace.cu`. The Gram matrix,
//! the solves and the weights stay on the device.

use super::{Arg, CudaSpace, DevScalars, DevVector, Module, u};
use crate::backend::cuda::runtime::common::BLOCK;
use crate::backend::cuda::runtime::cublas;
use crate::core::error::Result;
use crate::kernels::linalg::C64;
use crate::solvers::kspace::calib::Ops;
use crate::solvers::kspace::calib::{Calib, Systems, Uploaded, probe};
use crate::solvers::kspace::noise::GRID;
use crate::solvers::space::Space;
use std::ops::Range;

pub(crate) static MODULE: Module = Module {
    name: "solvers_kspace.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("lattice.cuh"),
        include_str!("kspace.cu")
    ),
    kernels: &[
        "kc_windows",
        "kc_ridge",
        "kc_gather",
        "kc_place",
        "kc_scatter",
        "kc_points",
        "kc_probe",
        "kc_amp",
        "kc_p95",
    ],
};

/// The scratch of one launch of `kc_ridge` at most; the solves beyond it run in further launches.
const SCRATCH_BYTES: usize = 256 << 20;

/// u32 values at `ptr`.
pub struct DevIndices {
    pub(super) ptr: u64,
    pub(super) len: usize,
}

/// Complex128 values at `ptr`.
pub struct DevWide {
    pub(super) ptr: u64,
    pub(super) len: usize,
}

impl CudaSpace {
    pub(super) fn wide_of(&self, len: usize) -> Result<DevWide> {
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

pub(super) fn holds(what: &str, have: usize, need: usize) -> Result<()> {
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

    fn solve_scratch(&self, sys: &[Systems]) -> Result<DevWide> {
        let one = |s: &Systems| {
            let (n, nt) = (s.largest(), s.nt);
            batch(n, nt, s.count() * self.items()) * n * (n + nt)
        };
        self.wide_of(sys.iter().map(one).max().unwrap_or(0))
    }

    /// The windows of every item, then the work area of cuBLAS.
    fn gram_scratch(&self, c: &[Calib]) -> Result<DevWide> {
        let windows = c.iter().map(Calib::entries).max();
        self.wide_of(self.items() * windows.unwrap_or(0) + cublas::WORK_BYTES / 16)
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
        let windows = self.items() * c.entries();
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

    fn share_wide(&self, n: usize, x: &mut DevWide) -> Result<()> {
        holds("shared matrices", x.len, self.items() * n)?;
        // One complex128 is two elements of the vector `share` copies.
        super::sms::share(self, x.ptr, 2 * n)
    }

    fn read_wide(&self, x: &DevWide) -> Result<Option<Vec<C64>>> {
        self.l.as_ref().map(|l| l.read(x.ptr, x.len)).transpose()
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
        let (n, nt, per) = (sys.largest(), sys.nt, self.per_item(weights.len)?);
        holds("gram", gram.len, self.items() * un * un)?;
        holds("weights", per, sys.weights())?;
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
        (coils, hw, outs): (usize, usize, usize),
        (offsets, taps): (&DevIndices, usize),
        (points, count): (&DevIndices, usize),
        (places, place_hw): (&DevIndices, usize),
        (weights, at): (&DevVector, usize),
        items: Range<usize>,
        y: &DevVector,
        scratch: &mut DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        holds("taps", offsets.len, taps)?;
        holds("points", points.len, count)?;
        holds("coil data", y.len, self.items() * coils * hw)?;
        holds("places", places.len, count)?;
        holds("filled planes", out.len, self.items() * outs * place_hw)?;
        let (per, n) = (self.per_item(weights.len)?, taps * coils);
        holds("weights", per, at + n * outs)?;
        let sources = self.items() * n * count;
        let all = self.items() * (n + outs) * count;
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
                    (count, outs, n),
                    (scratch.ptr + (8 * k * n * count) as u64, count),
                    (weights.ptr + (8 * (item * per + at)) as u64, n),
                    (result + (8 * k * outs * count) as u64, count),
                    work,
                )?;
            }
        }
        let mut a = [
            Arg::P(result),
            Arg::P(places.ptr),
            u(count),
            u(outs),
            Arg::L(place_hw as u64),
            Arg::P(out.ptr),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_place", (count * outs, items.len()), &mut a)
    }

    fn interpolate_points(
        &self,
        (coils, hw): (usize, usize),
        (sys, ids): (&Systems, &Uploaded<DevIndices>),
        offsets: &DevIndices,
        (points, pattern, count): (&DevIndices, &DevIndices, usize),
        items: Range<usize>,
        y: &DevVector,
        weights: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        holds("points", points.len.min(pattern.len), count)?;
        holds("coil data", y.len.min(out.len), self.items() * coils * hw)?;
        let per = self.per_item(weights.len)?;
        holds("weights", per, sys.weights())?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(weights.ptr),
            Arg::L(per as u64),
            Arg::P(ids.start.ptr),
            Arg::P(ids.sources.ptr),
            Arg::P(offsets.ptr),
            Arg::P(points.ptr),
            Arg::P(pattern.ptr),
            u(count),
            u(coils),
            Arg::L(hw as u64),
            Arg::P(out.ptr),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_points", (count * coils, items.len()), &mut a)
    }

    fn amplification(
        &self,
        c: &Calib,
        (sys, ids): (&Systems, &Uploaded<DevIndices>),
        items: Range<usize>,
        y: &DevVector,
        weights: &DevVector,
        out_of: &mut DevWide,
        out: &DevScalars,
    ) -> Result<()> {
        let (h, w) = c.plane;
        let ((nh, nw), (top, left, height, width)) = probe(c, GRID);
        let (per, wper) = (self.per_item(out_of.len)?, self.per_item(weights.len)?);
        holds("probe", per, nh * nw * (c.coils + 1))?;
        holds("weights", wper, sys.weights())?;
        holds("coil data", y.len, self.items() * c.coils * h * w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(out_of.ptr),
            Arg::L(per as u64),
            u(c.coils),
            u(h),
            u(w),
            u(top),
            u(left),
            u(height),
            u(width),
            u(nh),
            u(nw),
            u(items.start),
            u(items.len()),
        ];
        let pixels = nh * nw;
        self.run_in(&MODULE, "kc_probe", (pixels * c.coils, items.len()), &mut a)?;
        let mut a = [
            Arg::P(weights.ptr),
            Arg::L(wper as u64),
            Arg::P(ids.start.ptr),
            Arg::P(ids.sources.ptr),
            u(sys.count()),
            Arg::P(out_of.ptr),
            Arg::L(per as u64),
            u(c.coils),
            u(c.window.0),
            u(c.window.1),
            u(nh),
            u(nw),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_amp", (pixels, items.len()), &mut a)?;
        let mut a = [
            Arg::P(out_of.ptr),
            Arg::L(per as u64),
            u(c.coils),
            u(pixels),
            Arg::P(out.ptr),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "kc_p95", (pixels, items.len()), &mut a)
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
        let (total, per) = (sys.sources.len(), self.per_item(weights.len)?);
        holds("weights", per, sys.weights())?;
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
pub(super) const MODULES: &[&super::Module] = &[
    &MODULE,
    &super::vcc::MODULE,
    &super::sms::MODULE,
    &super::ghost::MODULE,
    &super::nullspace::MODULE,
    &super::unfold::MODULE,
    &super::grog::MODULE,
    &super::gmap::MODULE,
    &super::stencil::MODULE,
];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = &[
    (
        "solver:epi_ghost",
        super::super::precision_tests::Class::RelPeak(1e-5),
        "test_solvers_epi_ghost.py",
    ),
    (
        "solver:grog",
        super::super::precision_tests::Class::RelPeak(1e-5),
        "test_solvers_grog.py",
    ),
    (
        "solver:sense_unfold",
        super::super::precision_tests::Class::RelPeak(1e-5),
        "test_solvers_sense_unfold.py",
    ),
    (
        "solver:grappa",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_kspace.py",
    ),
    (
        "solver:grappa_gfactor",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_grappa_gfactor.py",
    ),
    (
        "solver:spirit",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_kspace.py",
    ),
    (
        "solver:slice_grappa",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_slice_grappa.py",
    ),
    (
        "solver:sms_sense",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_sms_sense.py",
    ),
    (
        "solver:spirit_pocs",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_spirit_pocs.py",
    ),
    (
        "solver:l1_spirit",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_spirit_pocs.py",
    ),
    (
        "solver:ac_loraks",
        super::super::precision_tests::Class::RelPeak(1e-3),
        "test_solvers_ac_loraks.py",
    ),
    (
        "solver:giraf",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_giraf.py",
    ),
    (
        "solver:pruno",
        super::super::precision_tests::Class::RelPeak(1e-3),
        "test_solvers_pruno.py",
    ),
    (
        "solver:vcc",
        super::super::precision_tests::Class::RelPeak(1e-6),
        "test_solvers_vcc.py",
    ),
    (
        "solver:vcc_maps",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_vcc.py",
    ),
    (
        "solver:pars",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_pars.py",
    ),
    (
        "solver:pils",
        super::super::precision_tests::Class::RelPeak(1e-5),
        "test_solvers_pils.py",
    ),
    (
        "solver:smash",
        super::super::precision_tests::Class::RelPeak(1e-4),
        "test_solvers_smash.py",
    ),
    (
        "solver:unfold",
        super::super::precision_tests::Class::RelPeak(1e-5),
        "test_solvers_unfold.py",
    ),
];
