//! The device half of `solvers/fit/lcm.rs`: a block of threads fits one voxel in a part of the
//! workspace, a launch a chunk of voxels.

use super::fit::DevTable;
use super::lowrank::dense::DevMat;
use super::{Arg, CudaSpace, DevVector, Module, u};
use crate::backend::cuda::runtime::common::BLOCK;
use crate::core::error::{Error, Result};
use crate::solvers::fit::lcm::{Lcm, Mixtures, even};

pub(super) static MODULE: Module = Module {
    name: "solvers_fit_lcm.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("fit_lcm_team.cu"),
        include_str!("fit_lcm_model.cu"),
        include_str!("fit_lcm.cu")
    ),
    kernels: &["lc_fit", "lc_hankel"],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_fit_basis.py";
    &[
        ("solver:quest", RelPeak(1e-3), T),
        ("solver:spectrum_basis_fit", RelPeak(1e-3), T),
    ]
};

/// Bytes of the voxels one launch may hold, and the fewest it holds.
const CHUNK: usize = 512 << 20;
const FEWEST: usize = 16;

/// Float64 values one voxel works in: `LcSpace` of `fit_lcm_team.cu`.
fn doubles(job: &Lcm) -> usize {
    let (k, r, q) = (job.k, job.rows(), job.unknowns());
    let m = job.window.map_or(0, |w| w.m);
    let c = 3 * k + 2;
    let pairs = if m > 0 {
        c * (c + 1) / 2
    } else {
        k * (k + 1) / 2
    };
    let entries = pairs.max(3 * job.columns()).max(BLOCK as usize);
    let both = if m > 0 { 2 } else { 1 };
    let complex = 2 * job.n + 4 * r + 2 * both * k * r + 4 * m;
    complex + 2 * r + 12 * entries + 7 * even(q) + 4 * even(q * q)
}

impl Mixtures for CudaSpace {
    fn lcm(
        &self,
        job: &Lcm,
        table: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        super::same("series", y.len, self.items * job.n * job.h_w)?;
        super::same("table", table.len, job.table_len())?;
        super::same("planes", planes.len, self.items * job.planes() * job.h_w)?;
        let voxels = self.items * job.h_w;
        let each = doubles(job);
        let chunk = (CHUNK / (8 * each)).max(FEWEST).min(voxels);
        let work = self.take(8 * each * chunk)?;
        let w = job.window;
        for from in (0..voxels).step_by(chunk) {
            let mut a = [
                Arg::P(y.ptr),
                Arg::P(table.ptr),
                Arg::P(planes.ptr),
                Arg::P(work),
                Arg::L(each as u64),
                Arg::L(from as u64),
                Arg::L(job.h_w as u64),
                u(job.planes()),
                u(job.n),
                u(job.skip),
                u(job.k),
                u(job.rows()),
                u(w.map_or(0, |w| w.m)),
                // Two's complement: the kernel reads an int.
                Arg::U(w.map_or(0, |w| w.first as i32 as u32)),
                u(job.splines()),
                u(job.shifts()),
                Arg::D(w.map_or(0.0, |w| w.smooth)),
                Arg::D(w.map_or(0.0, |w| w.ppm)),
                Arg::D(job.dt),
                Arg::D(job.reach),
                Arg::D(job.widest),
                Arg::D(job.shift(job.shifts() / 2 + 1)),
                Arg::D(job.effective()),
                Arg::D(job.sd[0]),
                Arg::D(job.sd[1]),
                Arg::D(job.sd[2]),
                Arg::U(job.max_iter),
                Arg::D(job.gtol),
                Arg::D(job.xtol),
                Arg::D(job.limit),
                Arg::U(job.curve.into()),
            ];
            let blocks = chunk.min(voxels - from);
            self.run_in(&MODULE, "lc_fit", (blocks * BLOCK as usize, 1), &mut a)?;
        }
        Ok(())
    }

    fn hankel_grams(
        &self,
        y: &DevVector,
        (n, h_w): (usize, usize),
        points: usize,
        grams: &mut DevMat,
    ) -> Result<()> {
        super::same("series", y.len, self.items * n * h_w)?;
        super::same("grams", grams.count, self.items * h_w)?;
        if grams.count > 65535 {
            return Err(Error::Unsupported(format!(
                "a background model of {} voxels in one call; at most 65535",
                grams.count
            )));
        }
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(grams.ptr),
            u(n),
            u(points),
            u(grams.cols),
            Arg::L(h_w as u64),
        ];
        let entries = grams.cols * grams.cols;
        self.run_in(&MODULE, "lc_hankel", (entries, grams.count), &mut a)
    }
}
