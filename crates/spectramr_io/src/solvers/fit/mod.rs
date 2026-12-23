//! Lane: voxelwise fits and dictionary matching. An item is a slice whose pixels are fitted
//! independently along the coupled axis; a failed voxel is NaN with `valid` 0.
//!
//! An engine is one backend operation that writes its maps into one vector of planes
//! `(items, planes, h, w)`; [`Ops::unstack`] deals them out to the outputs. Every check of the
//! axis values is made on the host from [`Ops::host`], and the workspace depends on shapes only.

use super::algo::{Algorithm, Takes};
use super::meta::*;
use super::methods::{Inputs, Record, Stat};
use super::space::{C32, Op, Space, num, per};
use super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::core::error::{Error, Result};

mod cpu;
mod cpu_amares;
mod cpu_dsc;
mod cpu_linfit;
mod cpu_lm;
mod cpu_lm_models;
mod cpu_lm_perfusion;
mod cpu_match;
mod cpu_phase;
mod cpu_tensor;
mod cpu_varpro;
pub mod jobs;

pub use jobs::*;

#[cfg(feature = "cuda")]
use crate::kernels::linalg::eigh::C64;

/// The `K` leading eigenvectors `(T, K)` of a Gram, `K` and the share of the energy they keep.
#[cfg(feature = "cuda")]
pub(crate) fn gram_basis(g: &[C64], t: usize, rule: Compress) -> Result<(Vec<C32>, usize, f64)> {
    cpu_match::basis(g, t, rule)
}

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {
    /// Float64 constants built on the host.
    type Table;
    /// `len` values, zero while `values` is `None`.
    fn table(&self, len: usize, values: Option<&[f64]>) -> Result<Self::Table>;
    /// An input array on the host: a sync on CUDA, `None` while measuring.
    fn host(&self, w: &Self::Weights) -> Result<Option<Vec<f64>>>;
    /// Deals the planes of `src`, `(items, planes, h, w)`, to `out` in order, each taking as many
    /// as it holds; planes beyond the last output are dropped.
    fn unstack(&self, hw: usize, src: &Self::Vector, out: &mut [Self::Vector]) -> Result<()>;
    /// Every element of `x` becomes `v + 0i`.
    fn fill(&self, v: f64, x: &mut Self::Vector) -> Result<()>;
    /// The linear fit of [`Linfit`] with design `x`, `(E, P)`, over `y`, `(items, E, h, w)`.
    fn linfit(
        &self,
        job: &Linfit,
        x: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Phase`] of the coil images `y`, `(items, n + 1, C, h, w)`, scaled by `scale`, `(n,)`.
    fn phase(
        &self,
        job: &Phase,
        scale: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Varpro`] of `y`, `(items, E, h, w)`, over the tables of [`Varpro::table_len`].
    fn varpro(
        &self,
        job: &Varpro,
        tables: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Lm`] of `y`, `(items, E, h, w)`, with the table of [`Lm::table_len`] and the voxels'
    /// `aux`, `(1 or items, h, w)`.
    fn lm(
        &self,
        job: &Lm,
        table: &Self::Table,
        aux: Option<&Self::Weights>,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Dsc`] of `y`, `(items, E, h, w)`, with the table of [`Dsc::table_len`].
    fn deconvolve(
        &self,
        job: &Dsc,
        table: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Amares`] of `y`, `(items, E, h, w)`, with the table of [`Amares::table_len`].
    fn amares(
        &self,
        job: &Amares,
        table: &Self::Table,
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Tensor`] of the log-linear coefficients, `(items, 9, h, w)`.
    fn tensor(
        &self,
        job: &Tensor,
        coefficients: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
    /// [`Match`] of `y`, `(items, T, h, w)`, against `(dictionary (N, T), table (N, P))`.
    fn dict_match(
        &self,
        job: &Match,
        atoms: (&Self::Vector, &Self::Weights),
        y: &Self::Vector,
        planes: &mut Self::Vector,
    ) -> Result<()>;
}

impl Ops for CpuSpace<'_> {
    type Table = Vec<f64>;

    fn table(&self, len: usize, values: Option<&[f64]>) -> Result<Vec<f64>> {
        cpu::table(len, values)
    }

    fn host(&self, w: &CpuWeights) -> Result<Option<Vec<f64>>> {
        Ok(Some(w.get().iter().map(|&v| f64::from(v)).collect()))
    }

    fn unstack(&self, hw: usize, src: &CpuVector, out: &mut [CpuVector]) -> Result<()> {
        self.deal(hw, src, out)
    }

    fn fill(&self, v: f64, x: &mut CpuVector) -> Result<()> {
        x.get_mut()?.fill(C32::new(v as f32, 0.0));
        Ok(())
    }

    fn linfit(
        &self,
        job: &Linfit,
        x: &Vec<f64>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        cpu_linfit::run(self, job, x, y.get(), planes.get_mut()?)
    }

    fn phase(
        &self,
        job: &Phase,
        scale: &Vec<f64>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        cpu_phase::run(self, job, scale, y.get(), planes.get_mut()?)
    }

    fn varpro(
        &self,
        job: &Varpro,
        tables: &Vec<f64>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        cpu_varpro::run(self, job, tables, y.get(), planes.get_mut()?)
    }

    fn lm(
        &self,
        job: &Lm,
        table: &Vec<f64>,
        aux: Option<&CpuWeights>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        let aux = aux.map(|w| w.get());
        cpu_lm::run(self, job, table, aux, y.get(), planes.get_mut()?)
    }

    fn deconvolve(
        &self,
        job: &Dsc,
        table: &Vec<f64>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        cpu_dsc::run(self, job, table, y.get(), planes.get_mut()?)
    }

    fn amares(
        &self,
        job: &Amares,
        table: &Vec<f64>,
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        cpu_amares::run(self, job, table, y.get(), planes.get_mut()?)
    }

    fn tensor(&self, job: &Tensor, c: &CpuVector, planes: &mut CpuVector) -> Result<()> {
        cpu_tensor::run(self, job, c.get(), planes.get_mut()?)
    }

    fn dict_match(
        &self,
        job: &Match,
        (dictionary, table): (&CpuVector, &CpuWeights),
        y: &CpuVector,
        planes: &mut CpuVector,
    ) -> Result<()> {
        let atoms = (dictionary.get(), table.get());
        cpu_match::run(self, job, atoms, y.get(), planes.get_mut()?)
    }
}

/// Records the share of voxels set in the `valid` plane of every item.
fn record_valid<S: Ops>(s: &S, valid: &S::Vector, h_w: usize, rec: &Record<S>) -> Result<()> {
    let share = rec.at(Stat::ValidShare);
    s.dot(valid, valid, share)?;
    s.map(Op::Div, per(share), num(h_w as f64), share)
}

const DIRECT: Algorithm = Algorithm {
    name: "per_voxel_direct",
    takes: Takes::Nothing,
};

/// What the rows of the lane share.
const FIT: SolverMeta = SolverMeta {
    name: "",
    doc: "",
    citation: "",
    family: Family::PixelFit,
    algorithm: DIRECT,
    operator: "none",
    regularisers: &[],
    tier: 1,
    input_domain: Domain::Image,
    solve_domain: Domain::Image,
    output_domain: Domain::Image,
    trajectory: Trajectory::Cartesian,
    sampling: Sampling::Any,
    accel_limit: "none",
    workflows: &[Workflow::Quantitative],
    task: Task::ParameterMapping,
    signal_model: None,
    voxelwise: true,
    coupled: &["echo"],
    map_sets: Axis::One,
    required: &[],
    optional: &[],
    arrays: &[],
    outputs: &[],
    quality: &[],
    linear: false,
    convergence: Convergence::Direct,
    exact_prox: true,
    draws: false,
    params: &[],
    refuse: nothing,
};

/// A float32 output map, one plane per item.
const fn map(name: &'static str, unit: &'static str) -> OutputSpec {
    OutputSpec {
        name,
        real: true,
        unit,
        dims: &[Dim::Plane],
    }
}

/// The root of the weighted sum of squared residuals, in the unit of what was fitted.
const RESIDUAL: OutputSpec = map("residual", "as_input");
/// 1 where the fit met its conditions; 0 where every map is NaN.
const VALID: OutputSpec = map("valid", "ratio");

const fn axis_array(name: &'static str, unit: &'static str, doc: &'static str) -> ArraySpec {
    ArraySpec::real(name, 1, doc).in_unit(unit)
}

/// The dim 0 of array `name` is the extent of the coupled axis and at least `least`.
fn axis_len(method: &str, s: &super::check::Shape, name: &str, least: usize) -> Result<()> {
    let frames = s.coils.grid.frames;
    let got = s.array(name).map(|d| d[0]);
    if got != Some(frames) || frames < least || s.coils.coils != 1 {
        return Err(Error::Value(format!(
            "{method}: needs an image series (..., E, H, W) with E >= {least} and one value of \
             {name} per E; got E = {frames}, {} coil(s) and {name} of length {got:?}",
            s.coils.coils
        )));
    }
    Ok(())
}

/// The values of the axis array `name` on the host (zeros while measuring), and whether they are
/// real. Held to `at_least` distinct finite values, none below `low`.
fn axis_values<S: Ops>(
    s: &S,
    i: &Inputs<S>,
    (method, name): (&str, &str),
    (at_least, low): (usize, f64),
) -> Result<Option<Vec<f64>>> {
    let w = i
        .real(name)
        .ok_or_else(|| Error::Value(format!("{method}: requires the array {name}")))?;
    let Some(v) = s.host(w.0)? else {
        return Ok(None);
    };
    let mut sorted = v.clone();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    if v.iter().any(|v| !v.is_finite() || *v < low) || sorted.len() < at_least {
        return Err(Error::Value(format!(
            "{method}: {name} must hold at least {at_least} distinct values, all >= {low:e}; got {v:?}"
        )));
    }
    Ok(Some(v))
}

mod adc_loglin;
mod amares;
mod b0_two_echo;
mod dsc_svd;
mod dti_wls;
mod gamma_variate_fit;
mod ivim_lm;
mod ivim_segmented;
mod linfit;
mod lm;
mod mrf_match;
mod mrf_match_svd;
mod pc_velocity;
mod r2star_b0_lm;
mod r2star_varpro;
mod t1_ir;
mod t1_vfa;
mod t1_vfa_lm;
mod t2_loglin;
mod tofts_linear;
mod tofts_lm;
mod varpro;

super::methods::methods! {
    linfit,
    t2_loglin,
    adc_loglin,
    pc_velocity,
    b0_two_echo,
    t1_ir,
    r2star_varpro,
    mrf_match,
    mrf_match_svd,
    r2star_b0_lm,
    t1_vfa,
    t1_vfa_lm,
    dti_wls,
    ivim_segmented,
    ivim_lm,
    tofts_linear,
    tofts_lm,
    gamma_variate_fit,
    dsc_svd,
    amares,
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_lm;
