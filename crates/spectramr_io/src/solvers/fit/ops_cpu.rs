//! [`Ops`] on the host.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::jobs::*;
use super::{Ops, cpu, cpu_amares, cpu_dsc, cpu_linfit, cpu_lm, cpu_match, cpu_phase};
use super::{cpu_tensor, cpu_varpro};
use crate::core::error::Result;

impl Ops for CpuSpace<'_> {
    type Table = Vec<f64>;

    fn table(&self, len: usize, values: Option<&[f64]>) -> Result<Vec<f64>> {
        cpu::table(len, values)
    }

    fn held(&self, values: Vec<f64>) -> Result<Vec<f64>> {
        Ok(values)
    }

    fn build_threads(&self) -> usize {
        self.threads()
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
        cpu_match::run(self, job, atoms, y.get(), planes.get_mut()?, None)
    }
}
