//! The device half of `solvers/field/regions.rs`.

use super::{Arg, CudaSpace, DevVector, DevWeights, Module, lead, same, u};
use crate::core::error::Result;
use crate::solvers::field::{Dims, Regions, Trust};
use crate::solvers::space::{Lead, Space};

static MODULE: Module = Module {
    name: "solvers_field_regions.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("forest.cuh"),
        include_str!("field_regions.cu")
    ),
    kernels: &[
        "fr_trust", "fr_best", "fr_hook", "fr_sums", "fr_turn", "fr_marks", "fo_start", "fo_flat",
    ],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the file is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_unwrap_quality.py";
    &[
        ("solver:unwrap_quality", RelPeak(2e-7), T),
        ("solver:unwrap_quality_3d", RelPeak(2e-7), T),
    ]
};

impl Regions for CudaSpace {
    fn trust(
        &self,
        d: Dims,
        rule: Trust,
        (z, phi): (&DevVector, &mut DevVector),
        (w, l): (&DevWeights, Lead),
        trust: &mut DevVector,
    ) -> Result<()> {
        let n: usize = d.iter().product();
        for x in [z, &*phi, &*trust] {
            same("volumes", x.len, self.items * n)?;
        }
        same("weights", w.len, l.items * l.frames * d[1] * d[2])?;
        let [li, lf] = lead(l);
        let mut a = [
            Arg::U(rule as u32),
            Arg::P(z.ptr),
            Arg::P(phi.ptr),
            Arg::P(w.ptr),
            li,
            lf,
            Arg::P(trust.ptr),
            u(d[0]),
            u(d[1]),
            u(d[2]),
            u(self.items),
        ];
        self.run_in(&MODULE, "fr_trust", (n, self.items), &mut a)
    }

    fn phase_forest(
        &self,
        d: Dims,
        (trust, phi): (&DevVector, &DevVector),
        [best, next]: &mut [DevVector; 2],
        forest: &mut DevVector,
    ) -> Result<()> {
        let n: usize = d.iter().product();
        for x in [trust, phi, &*best, &*next, &*forest] {
            same("volumes", x.len, self.items * n)?;
        }
        let [dd, dh, dw] = d.map(u);
        let (items, shape) = (u(self.items), (n, self.items));
        let from = [Arg::P(trust.ptr), Arg::P(phi.ptr), Arg::P(forest.ptr)];
        self.forest_rounds(&MODULE, (n, &*forest, best, next), |best, next| {
            let [q, p, f] = from;
            let mut a = [q, p, f, Arg::P(best.ptr), dd, dh, dw, items];
            self.run_in(&MODULE, "fr_best", shape, &mut a)?;
            let (best, next) = (Arg::P(best.ptr), Arg::P(next.ptr));
            let mut a = [q, p, f, best, next, dd, dh, dw, items];
            self.run_in(&MODULE, "fr_hook", shape, &mut a)
        })
    }

    fn turn(
        &self,
        d: Dims,
        (trust, phi, forest): (&DevVector, &DevVector, &DevVector),
        sums: &mut [DevVector; 3],
        theta: &mut DevVector,
    ) -> Result<()> {
        let n: usize = d.iter().product();
        for x in [trust, phi, forest, &*theta] {
            same("volumes", x.len, self.items * n)?;
        }
        for x in sums.iter_mut() {
            same("volumes", x.len, self.items * n)?;
            self.zero(x)?;
        }
        let (len, items, shape) = (Arg::L(n as u64), u(self.items), (n, self.items));
        let [phase, turns, count] = [0, 1, 2].map(|k| Arg::P(sums[k].ptr));
        let [q, p, f] = [trust, phi, forest].map(|x| Arg::P(x.ptr));
        let mut a = [p, f, phase, turns, count, len, items];
        self.run_in(&MODULE, "fr_sums", shape, &mut a)?;
        let to = Arg::P(theta.ptr);
        let mut a = [q, p, f, phase, turns, count, to, len, items];
        self.run_in(&MODULE, "fr_turn", shape, &mut a)?;
        let [dd, dh, dw] = d.map(u);
        // The sums are spent.
        let mut a = [q, p, f, phase, turns, dd, dh, dw, items];
        self.run_in(&MODULE, "fr_marks", shape, &mut a)
    }
}
