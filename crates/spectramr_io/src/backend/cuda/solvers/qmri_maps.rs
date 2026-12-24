//! The device half of `solvers/qmri/maps.rs`.

use super::fit::DevTable;
use super::{Arg, CudaSpace, DevVector, Module, u};
use crate::core::error::Result;
use crate::solvers::qmri::{Dixon, Maps, Near, Siegert};
use crate::solvers::space::Space;

static MODULE: Module = Module {
    name: "solvers_dixon.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("complex.cuh"),
        include_str!("dixon.cu"),
        include_str!("dixon_regions.cu")
    ),
    kernels: &[
        "dx_phasors",
        "dx_row_sums",
        "dx_choose",
        "dx_separate",
        "dx_forest_start",
        "dx_forest_best",
        "dx_forest_hook",
        "dx_forest_flat",
        "dx_votes",
        "dx_decide",
    ],
};

static SIEGERT: Module = Module {
    name: "solvers_siegert.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("siegert.cu")
    ),
    kernels: &["bs_field"],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE, &SIEGERT];

/// How close each method of the file is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    // The candidates are the same bits, so both take the same one.
    &[
        (
            "solver:dixon_two_point",
            RelPeak(2e-7),
            "test_solvers_dixon.py",
        ),
        (
            "solver:b1_bloch_siegert",
            RelPeak(2e-7),
            "test_solvers_b1_siegert.py",
        ),
    ]
};

impl Maps for CudaSpace {
    fn dixon_phasors(
        &self,
        job: &Dixon,
        table: &DevTable,
        y: &DevVector,
        both: &mut DevVector,
        sizes: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h * job.w;
        super::same("series", y.len, self.items * 2 * hw)?;
        super::same("phasors", both.len, self.items * 2 * hw)?;
        super::same("sizes", sizes.len, self.items * hw)?;
        super::same("table", table.len, Dixon::TABLE)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(both.ptr),
            Arg::P(sizes.ptr),
            Arg::L(hw as u64),
            Arg::D(1.0 / job.power_min),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_phasors", (hw, self.items), &mut a)
    }

    fn dixon_regions(
        &self,
        (h, w): (usize, usize),
        both: &DevVector,
        [best, next]: &mut [DevVector; 2],
        regions: &mut DevVector,
    ) -> Result<()> {
        let hw = h * w;
        super::same("regions", regions.len, self.items * hw)?;
        super::same("phasors", both.len, 2 * regions.len)?;
        super::same("best pairs", best.len, regions.len)?;
        super::same("next forest", next.len, regions.len)?;
        let (count, plane) = (u(self.items), (hw, self.items));
        let mut a = [Arg::P(regions.ptr), Arg::L(hw as u64), count];
        self.run_in(&MODULE, "dx_forest_start", plane, &mut a)?;
        // Each round at least halves the trees that still join another.
        for _ in 0..hw.next_power_of_two().trailing_zeros() {
            self.zero(best)?;
            let (both, forest) = (Arg::P(both.ptr), Arg::P(regions.ptr));
            let mut a = [both, forest, Arg::P(best.ptr), u(h), u(w), count];
            self.run_in(&MODULE, "dx_forest_best", plane, &mut a)?;
            let (best, next) = (Arg::P(best.ptr), Arg::P(next.ptr));
            let mut a = [both, forest, best, next, u(h), u(w), count];
            self.run_in(&MODULE, "dx_forest_hook", plane, &mut a)?;
            let mut a = [next, forest, Arg::L(hw as u64), count];
            self.run_in(&MODULE, "dx_forest_flat", plane, &mut a)?;
        }
        Ok(())
    }

    fn dixon_decide(
        &self,
        (h, w): (usize, usize),
        near: Option<Near<DevVector>>,
        (both, regions): (&DevVector, &DevVector),
        [votes, most]: &mut [DevVector; 2],
        chosen: &mut DevVector,
    ) -> Result<()> {
        let hw = h * w;
        super::same("chosen", chosen.len, self.items * hw)?;
        super::same("regions", regions.len, chosen.len)?;
        super::same("phasors", both.len, 2 * chosen.len)?;
        super::same("votes", votes.len, chosen.len)?;
        super::same("most votes", most.len, chosen.len)?;
        let (mut r, mut rows, mut totals) = (0, 0, 0);
        if let Some(n) = near {
            super::same("row sums", n.rows.len, chosen.len)?;
            super::same("row totals", n.totals.len, chosen.len)?;
            (r, rows, totals) = (n.r, n.rows.ptr, n.totals.ptr);
        }
        self.zero(votes)?;
        self.zero(most)?;
        let (both, regions) = (Arg::P(both.ptr), Arg::P(regions.ptr));
        let (votes, most) = (Arg::P(votes.ptr), Arg::P(most.ptr));
        let mut a = [
            both,
            regions,
            Arg::P(rows),
            Arg::P(totals),
            votes,
            most,
            u(h),
            u(w),
            u(r),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_votes", (hw, self.items), &mut a)?;
        let to = [Arg::P(chosen.ptr), Arg::L(hw as u64), u(self.items)];
        let mut a = [both, regions, votes, most, to[0], to[1], to[2]];
        self.run_in(&MODULE, "dx_decide", (hw, self.items), &mut a)
    }

    fn row_sums(
        &self,
        (h, w): (usize, usize),
        r: usize,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        super::same("window rows", x.len, self.items * h * w)?;
        super::same("row sums", out.len, x.len)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            u(h),
            u(w),
            u(r),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_row_sums", (h * w, self.items), &mut a)
    }

    fn dixon_choose(
        &self,
        (h, w): (usize, usize),
        r: usize,
        both: &DevVector,
        rows: &DevVector,
        chosen: &mut DevVector,
    ) -> Result<()> {
        super::same("chosen", chosen.len, self.items * h * w)?;
        super::same("row sums", rows.len, chosen.len)?;
        super::same("phasors", both.len, 2 * chosen.len)?;
        let mut a = [
            Arg::P(both.ptr),
            Arg::P(rows.ptr),
            Arg::P(chosen.ptr),
            u(h),
            u(w),
            u(r),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_choose", (h * w, self.items), &mut a)
    }

    fn dixon_separate(
        &self,
        job: &Dixon,
        table: &DevTable,
        r: usize,
        (y, chosen, rows): (&DevVector, &DevVector, &DevVector),
        planes: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h * job.w;
        super::same("series", y.len, self.items * 2 * hw)?;
        super::same("row sums", rows.len, self.items * hw)?;
        super::same("chosen", chosen.len, rows.len)?;
        super::same("planes", planes.len, self.items * Dixon::PLANES * hw)?;
        super::same("table", table.len, Dixon::TABLE)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(chosen.ptr),
            Arg::P(rows.ptr),
            Arg::P(table.ptr),
            Arg::P(planes.ptr),
            u(job.h),
            u(job.w),
            u(r),
            Arg::D(job.power_min),
            Arg::D(job.limit),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_separate", (hw, self.items), &mut a)
    }

    fn bloch_siegert(&self, job: &Siegert, y: &DevVector, planes: &mut DevVector) -> Result<()> {
        let hw = job.h_w;
        super::same("images", y.len, self.items * 2 * job.coils * hw)?;
        super::same("planes", planes.len, self.items * 4 * hw)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(planes.ptr),
            Arg::L(hw as u64),
            u(job.coils),
            Arg::D(job.k_bs),
            Arg::D(job.nominal),
            Arg::D(job.phase_max),
            Arg::D(job.power_min),
            Arg::D(job.spread),
            u(self.items),
        ];
        self.run_in(&SIEGERT, "bs_field", (hw, self.items), &mut a)
    }
}
