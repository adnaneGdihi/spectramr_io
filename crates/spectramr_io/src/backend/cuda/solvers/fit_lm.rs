//! The launches of the iterative fits, `fit_lm.cu` and `fit_amares.cu`.

use super::fit::{DevTable, MODULE};
use super::{Arg, CudaSpace, DevVector, DevWeights, u};
use crate::core::error::Result;
use crate::solvers::fit::{Amares, Lm, LmModel};

impl CudaSpace {
    /// [`Ops::lm`]: one kernel per model.
    pub(super) fn run_lm(
        &self,
        job: &Lm,
        table: &DevTable,
        aux: Option<&DevWeights>,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        super::same("series", y.len, self.items * job.e * job.h_w)?;
        super::same("table", table.len, job.table_len())?;
        super::same("planes", planes.len, self.items * job.planes() * job.h_w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(aux.map_or(0, |w| w.ptr)),
            Arg::L(aux.map_or(1, |w| w.len) as u64),
            Arg::P(planes.ptr),
            u(job.e),
            Arg::L(job.h_w as u64),
            u(job.model.maps()),
            Arg::U(job.max_iter),
            Arg::D(job.gtol),
            Arg::D(job.xtol),
            Arg::D(job.limit),
            Arg::D(job.floor),
            Arg::U(job.variance.into()),
            u(self.items),
        ];
        let kernel = match job.model {
            LmModel::R2StarB0 => "ft_lm_r2b0",
            LmModel::Vfa => "ft_lm_vfa",
            LmModel::Ivim => "ft_lm_ivim",
            LmModel::Tofts => "ft_lm_tofts",
            LmModel::ToftsNoVp => "ft_lm_tofts2",
            LmModel::Gamma => "ft_lm_gamma",
            LmModel::Buxton => "ft_lm_buxton",
            LmModel::Wassr => "ft_lm_wassr",
            LmModel::CestLorentzians => "ft_lm_cest",
        };
        self.run_in(&MODULE, kernel, (job.h_w, self.items), &mut a)
    }

    /// [`Ops::amares`]: one kernel per line count.
    pub(super) fn run_amares(
        &self,
        job: &Amares,
        table: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        super::same("series", y.len, self.items * job.e * job.h_w)?;
        super::same("table", table.len, job.table_len())?;
        super::same("planes", planes.len, self.items * job.planes() * job.h_w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(planes.ptr),
            u(job.e),
            u(job.skip),
            u(job.k),
            u(job.q),
            Arg::L(job.h_w as u64),
            Arg::D(job.dt),
            Arg::U(job.max_iter),
            Arg::D(job.gtol),
            Arg::D(job.xtol),
            Arg::D(job.limit),
            u(self.items),
        ];
        // The kernel whose local arrays hold the lines.
        let kernel = match job.k {
            ..=2 => "ft_amares2",
            3..=4 => "ft_amares4",
            _ => "ft_amares8",
        };
        self.run_in(&MODULE, kernel, (job.h_w, self.items), &mut a)
    }
}
