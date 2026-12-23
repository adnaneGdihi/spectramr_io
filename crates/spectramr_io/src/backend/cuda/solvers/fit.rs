//! The device half of `solvers/fit`: its backend operations and their kernel module, one
//! `static MODULE` over `common.cuh` and `fit.cu`, launched by `CudaSpace::run_in`.

use super::{Arg, CudaSpace, DevVector, DevWeights, Module, u};
use crate::core::error::{Error, Result};
use crate::solvers::fit::{Amares, Dsc, Linfit, Lm, LmModel, Match, Ops, Phase, Tensor, Varpro};

pub(super) static MODULE: Module = Module {
    name: "solvers_fit.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("fit.cu"),
        include_str!("fit_varpro.cu"),
        include_str!("fit_lm_models.cu"),
        include_str!("fit_lm_perfusion.cu"),
        include_str!("fit_lm.cu"),
        include_str!("fit_tensor.cu"),
        include_str!("fit_dsc.cu"),
        include_str!("fit_amares.cu"),
        include_str!("fit_match.cu")
    ),
    kernels: &[
        "ft_fill",
        "ft_linfit",
        "ft_phase",
        "ft_varpro",
        "ft_lm_r2b0",
        "ft_lm_vfa",
        "ft_lm_ivim",
        "ft_lm_tofts",
        "ft_lm_tofts2",
        "ft_lm_gamma",
        "ft_dsc",
        "ft_amares",
        "ft_tensor",
        "ft_gather",
        "ft_atoms",
        "ft_add",
        "ft_norms",
        "ft_best",
        "ft_picked",
    ],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_fit_cuda.py";
    const P: &str = "test_solvers_fit_perfusion.py";
    &[
        ("solver:linfit", RelPeak(1e-5), T),
        ("solver:t2_loglin", RelPeak(1e-5), T),
        ("solver:adc_loglin", RelPeak(1e-5), T),
        ("solver:pc_velocity", RelPeak(1e-5), T),
        ("solver:b0_two_echo", RelPeak(1e-5), T),
        ("solver:t1_ir", RelPeak(1e-4), T),
        ("solver:r2star_varpro", RelPeak(1e-4), T),
        ("solver:mrf_match", RelPeak(1e-5), T),
        ("solver:mrf_match_svd", RelPeak(1e-4), T),
        ("solver:r2star_b0_lm", RelPeak(1e-4), T),
        ("solver:t1_vfa", RelPeak(1e-4), T),
        ("solver:t1_vfa_lm", RelPeak(1e-4), T),
        ("solver:dti_wls", RelPeak(1e-4), T),
        ("solver:ivim_segmented", RelPeak(1e-4), P),
        ("solver:ivim_lm", RelPeak(1e-4), P),
        ("solver:tofts_linear", RelPeak(1e-4), P),
        ("solver:tofts_lm", RelPeak(1e-4), P),
        ("solver:gamma_variate_fit", RelPeak(1e-4), P),
        ("solver:dsc_svd", RelPeak(1e-4), P),
        ("solver:amares", RelPeak(1e-4), P),
    ]
};

/// Float64 constants at a device address.
pub struct DevTable {
    ptr: u64,
    len: usize,
}

impl Ops for CudaSpace {
    type Table = DevTable;

    fn table(&self, len: usize, values: Option<&[f64]>) -> Result<DevTable> {
        let t = DevTable {
            ptr: self.take(8 * len)?,
            len,
        };
        if let (Some(l), Some(v)) = (&self.l, values) {
            if v.len() != len {
                return Err(Error::Runtime(format!(
                    "a table of {len} values was given {}",
                    v.len()
                )));
            }
            l.upload(t.ptr, v)?;
        }
        Ok(t)
    }

    fn host(&self, w: &DevWeights) -> Result<Option<Vec<f64>>> {
        let Some(l) = &self.l else {
            return Ok(None);
        };
        let v: Vec<f32> = l.read(w.ptr, w.len)?;
        Ok(Some(v.into_iter().map(f64::from).collect()))
    }

    fn unstack(&self, hw: usize, src: &DevVector, out: &mut [DevVector]) -> Result<()> {
        let per_item = self.per_item(src.len)?;
        let mut at = 0;
        for x in out {
            let n = self.per_item(x.len)?;
            if !n.is_multiple_of(hw) || at + n > per_item {
                return Err(Error::Runtime(format!(
                    "an output of {n} elements at plane offset {at} of {per_item}"
                )));
            }
            if let Some(l) = &self.l {
                for i in 0..self.items {
                    let from = src.ptr + 8 * (i * per_item + at) as u64;
                    l.copy(x.ptr + 8 * (i * n) as u64, from, 8 * n)?;
                }
            }
            at += n;
        }
        Ok(())
    }

    fn fill(&self, v: f64, x: &mut DevVector) -> Result<()> {
        let n = self.per_item(x.len)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::F(v as f32),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "ft_fill", (n, self.items), &mut a)
    }

    fn linfit(
        &self,
        job: &Linfit,
        x: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        super::same("series", y.len, self.items * job.e * job.h_w)?;
        super::same("design", x.len, job.e * job.p)?;
        super::same("planes", planes.len, self.items * job.planes() * job.h_w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(x.ptr),
            Arg::P(planes.ptr),
            u(job.e),
            u(job.p),
            Arg::L(job.h_w as u64),
            u(job.planes()),
            Arg::U(job.rule as u32),
            Arg::U(job.signal_weights.into()),
            Arg::U(job.reweight),
            Arg::D(job.eps_abs),
            Arg::D(job.eps_rel),
            Arg::D(job.floor),
            u(self.items),
        ];
        self.run_in(&MODULE, "ft_linfit", (job.h_w, self.items), &mut a)
    }

    fn phase(
        &self,
        job: &Phase,
        scale: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        let data = (job.directions + 1) * job.coils * job.h_w;
        super::same("series", y.len, self.items * data)?;
        super::same("scales", scale.len, job.directions)?;
        super::same("planes", planes.len, self.items * job.planes() * job.h_w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(scale.ptr),
            Arg::P(planes.ptr),
            u(job.directions),
            u(job.coils),
            Arg::L(job.h_w as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "ft_phase", (job.h_w, self.items), &mut a)
    }

    fn varpro(
        &self,
        job: &Varpro,
        tables: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        super::same("series", y.len, self.items * job.e * job.h_w)?;
        super::same("tables", tables.len, job.table_len())?;
        super::same("planes", planes.len, self.items * job.planes() * job.h_w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(tables.ptr),
            Arg::P(planes.ptr),
            u(job.e),
            Arg::L(job.h_w as u64),
            u(job.grid),
            Arg::U(job.refine),
            Arg::U(job.constant.into()),
            Arg::U(job.magnitude.into()),
            Arg::U(job.polarity.into()),
            Arg::U(job.look_locker.into()),
            Arg::D(job.alpha),
            Arg::D(job.dof()),
            Arg::U(job.rule as u32),
            u(self.items),
        ];
        self.run_in(&MODULE, "ft_varpro", (job.h_w, self.items), &mut a)
    }

    fn lm(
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
        };
        self.run_in(&MODULE, kernel, (job.h_w, self.items), &mut a)
    }

    fn deconvolve(
        &self,
        job: &Dsc,
        table: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        super::same("series", y.len, self.items * job.e * job.h_w)?;
        super::same("table", table.len, job.table_len())?;
        super::same("planes", planes.len, self.items * Dsc::PLANES * job.h_w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(planes.ptr),
            u(job.e),
            u(job.lags),
            Arg::L(job.h_w as u64),
            Arg::D(job.dt),
            Arg::D(job.min_snr),
            u(self.items),
        ];
        self.run_in(&MODULE, "ft_dsc", (job.h_w, self.items), &mut a)
    }

    fn amares(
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
        self.run_in(&MODULE, "ft_amares", (job.h_w, self.items), &mut a)
    }

    fn tensor(&self, job: &Tensor, c: &DevVector, planes: &mut DevVector) -> Result<()> {
        super::same("coefficients", c.len, self.items * Tensor::FROM * job.h_w)?;
        super::same("planes", planes.len, self.items * Tensor::PLANES * job.h_w)?;
        let mut a = [
            Arg::P(c.ptr),
            Arg::P(planes.ptr),
            Arg::L(job.h_w as u64),
            Arg::D(job.floor),
            u(self.items),
        ];
        self.run_in(&MODULE, "ft_tensor", (job.h_w, self.items), &mut a)
    }

    fn dict_match(
        &self,
        job: &Match,
        atoms: (&DevVector, &DevWeights),
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        self.match_dev(job, atoms, y, planes)
    }
}
