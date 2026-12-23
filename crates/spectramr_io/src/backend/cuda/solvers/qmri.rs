//! The device half of `solvers/qmri`: its backend operations and their kernel module, one
//! `static MODULE` over `common.cuh` and `qmri.cu`. The matching is `fit_match.rs`.

use super::fit::DevTable;
use super::fit_match::Scratch;
use super::{Arg, CudaSpace, DevScalars, DevVector, DevWeights, Module, u};
use crate::core::error::Result;
use crate::solvers::fit::Match;
use crate::solvers::qmri::{Angle, Detect, Lookup, Ops};

pub(super) static MODULE: Module = Module {
    name: "solvers_qmri.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("qmri.cu")
    ),
    kernels: &[
        "qm_synthesize",
        "qm_detect",
        "qm_flip_angle",
        "qm_lookup_uni",
    ],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    &[
        ("solver:blip", RelPeak(1e-4), "test_solvers_qmri.py"),
        // Float64 closed forms rounded once to float32: libm and device differ in the last bit.
        ("solver:b1_dam", RelPeak(2e-7), "test_solvers_b1.py"),
        ("solver:b1_afi", RelPeak(2e-7), "test_solvers_b1.py"),
        (
            "solver:t1_mp2rage",
            RelPeak(2e-7),
            "test_solvers_mp2rage.py",
        ),
    ]
};

impl Ops for CudaSpace {
    type Projector = Scratch;

    fn atom_projector(&self, job: &Match, dictionary: &DevVector) -> Result<Scratch> {
        self.match_held(job, dictionary)
    }

    fn project_atoms(
        &self,
        held: &Scratch,
        job: &Match,
        atoms: (&DevVector, &DevWeights),
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        self.match_in(held, job, atoms, y, planes)
    }

    fn synthesize(
        &self,
        h_w: usize,
        dictionary: &DevVector,
        planes: &DevVector,
        x: &mut DevVector,
    ) -> Result<()> {
        let t = x.len / (self.items * h_w);
        super::same("synthesis", x.len, self.items * t * h_w)?;
        super::same("match planes", planes.len, self.items * 5 * h_w)?;
        super::same("dictionary", dictionary.len % t.max(1), 0)?;
        let n = t * h_w;
        let mut a = [
            Arg::P(dictionary.ptr),
            Arg::P(planes.ptr),
            Arg::P(x.ptr),
            u(t),
            Arg::L(h_w as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "qm_synthesize", (n, self.items), &mut a)
    }

    fn flip_angle(&self, job: &Angle, y: &DevVector, planes: &mut DevVector) -> Result<()> {
        let hw = job.h_w;
        super::same("images", y.len, self.items * 2 * hw)?;
        super::same("planes", planes.len, self.items * 3 * hw)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(planes.ptr),
            Arg::L(hw as u64),
            Arg::D(job.ratio),
            Arg::D(job.nominal),
            Arg::D(job.power_min),
            u(self.items),
        ];
        self.run_in(&MODULE, "qm_flip_angle", (hw, self.items), &mut a)
    }

    fn lookup_uni(
        &self,
        job: &Lookup,
        table: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h_w;
        super::same("images", y.len, self.items * 2 * hw)?;
        super::same("planes", planes.len, self.items * 3 * hw)?;
        super::same("table", table.len, 2 * job.entries)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(planes.ptr),
            Arg::L(hw as u64),
            u(job.entries),
            Arg::D(job.power_min),
            u(self.items),
        ];
        self.run_in(&MODULE, "qm_lookup_uni", (hw, self.items), &mut a)
    }

    fn detect(
        &self,
        job: &Detect,
        x: &DevVector,
        z: &DevVector,
        maps: Option<&DevVector>,
        energy_min: &DevScalars,
        planes: &mut DevVector,
    ) -> Result<()> {
        let (hw, q) = (job.h_w, job.columns);
        super::same("series", x.len, self.items * job.frames * hw)?;
        super::same("data-consistent series", z.len, x.len)?;
        super::same("planes", planes.len, self.items * (q + 4) * hw)?;
        if let Some(m) = maps {
            super::same("maps", m.len, job.maps.0 * job.maps.1 * job.coils * hw)?;
        }
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(z.ptr),
            Arg::P(maps.map_or(0, |m| m.ptr)),
            Arg::P(energy_min.ptr),
            Arg::P(planes.ptr),
            u(job.frames),
            Arg::L(hw as u64),
            u(job.coils),
            u(job.maps.0),
            u(job.maps.1),
            u(q),
            Arg::D(job.match_min),
            u(self.items),
        ];
        self.run_in(&MODULE, "qm_detect", (hw, self.items), &mut a)
    }
}
