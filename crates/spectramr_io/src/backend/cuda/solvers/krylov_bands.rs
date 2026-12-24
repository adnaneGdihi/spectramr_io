//! The device half of `solvers/krylov/bands.rs` and its kernel module.

use super::krylov::DevSmall;
use super::{Arg, CudaSpace, DevScalars, DevVector, DevWeights, Module, same, u};
use crate::core::error::Result;
use crate::solvers::krylov::bands::{Bands, Curve, Damp, GRID};

pub(super) static BANDS: Module = Module {
    name: "solvers_krylov_bands.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("krylov_bands.cu")
    ),
    kernels: &[
        "kb_curve",
        "kb_spread",
        "kb_cost",
        "kb_pick",
        "kb_soft",
        "kb_mean",
        "kb_next",
    ],
};

impl Bands for CudaSpace {
    fn curve(
        &self,
        kind: Curve,
        eps: &DevScalars,
        a: &DevVector,
        b: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        same("curve", a.len, out.len)?;
        same("curve", b.len, out.len)?;
        let n = self.per_item(out.len)? / 2;
        let mut args = [
            Arg::P(eps.ptr),
            Arg::P(a.ptr),
            Arg::P(b.ptr),
            Arg::P(out.ptr),
            Arg::U(kind as u32),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&BANDS, "kb_curve", (n, self.items), &mut args)
    }

    fn spread(
        &self,
        spectra: &DevWeights,
        (a, c, items): (&DevWeights, &DevWeights, usize),
        z: &DevVector,
        tau: &mut DevSmall,
    ) -> Result<()> {
        let (n, bands) = (self.per_item(z.len)?, tau.len);
        same("band spectra", spectra.len, bands * n)?;
        same("k-space weights", a.len, items * n)?;
        same("k-space weights", c.len, items * n)?;
        let args = [
            Arg::P(spectra.ptr),
            Arg::P(a.ptr),
            Arg::P(c.ptr),
            Arg::U((items > 1).into()),
            Arg::P(z.ptr),
            Arg::L(n as u64),
            u(bands),
            u(self.items),
        ];
        let groups = (self.items * bands, self.items * bands);
        let out = DevScalars::at(tau.ptr);
        self.reduce_groups((&BANDS, "kb_spread"), n, groups, &args, false, &out)
    }

    fn damp(
        &self,
        job: &Damp,
        (r, tau): (&DevVector, &DevSmall),
        t: &mut DevSmall,
        work: &mut DevSmall,
        (g, next): (&mut DevVector, &mut DevVector),
    ) -> Result<()> {
        let (each, n, items) = (self.per_item(r.len)?, job.band.count(), self.items);
        same("band work", work.len, GRID)?;
        same("damped", g.len, r.len)?;
        same("damped", next.len, r.len)?;
        let (b, bands) = job.index;
        let top = Arg::D(job.top());
        // The band's place: b, bands, y, x, bw, w.
        let (y, x) = (u(job.band.at.0), u(job.band.at.1));
        let (bw, w) = (u(job.band.size.1), u(job.width));
        let (rp, gp, tp, each) = (
            Arg::P(r.ptr),
            Arg::P(g.ptr),
            Arg::P(t.ptr),
            Arg::L(each as u64),
        );
        let (long, all) = (Arg::L(n as u64), u(items));
        let args = [
            rp,
            Arg::P(tau.ptr),
            top,
            each,
            u(b),
            u(bands),
            y,
            x,
            bw,
            w,
            u(GRID),
            long,
            all,
        ];
        let out = DevScalars::at(work.ptr);
        let groups = (items * GRID, items * GRID);
        self.reduce_groups((&BANDS, "kb_cost"), n, groups, &args, false, &out)?;
        let mut args = [
            Arg::P(work.ptr),
            Arg::P(tau.ptr),
            top,
            u(b),
            u(bands),
            u(GRID),
            tp,
            all,
        ];
        self.run_in(&BANDS, "kb_pick", (1, items), &mut args)?;
        let mut args = [rp, tp, gp, each, u(b), u(bands), y, x, bw, w, long, all];
        self.run_in(&BANDS, "kb_soft", (n, items), &mut args)?;
        for what in 0..if job.fitted { 3 } else { 1 } {
            let args = [
                rp,
                gp,
                tp,
                Arg::P(work.ptr),
                each,
                u(b),
                u(bands),
                y,
                x,
                bw,
                w,
                u(what),
                long,
                all,
            ];
            let out = DevScalars::at(work.ptr + (8 * what * items) as u64);
            self.reduce_groups((&BANDS, "kb_mean"), n, (items, items), &args, false, &out)?;
        }
        let mut args = [
            rp,
            gp,
            Arg::P(work.ptr),
            Arg::P(next.ptr),
            each,
            Arg::U(job.fitted.into()),
            y,
            x,
            bw,
            w,
            long,
            all,
        ];
        self.run_in(&BANDS, "kb_next", (n, items), &mut args)
    }
}
