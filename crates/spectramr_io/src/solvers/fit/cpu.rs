//! The lane's host helpers: tables, the dealing of planes and the pixel loop of the engines.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, CpuVector};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};

/// Pixels one task solves.
const RUN: usize = 1024;

pub fn table(len: usize, values: Option<&[f64]>) -> Result<Vec<f64>> {
    match values {
        None => Ok(vec![0.0; len]),
        Some(v) if v.len() == len => Ok(v.to_vec()),
        Some(v) => Err(Error::Runtime(format!(
            "a table of {len} values was given {}",
            v.len()
        ))),
    }
}

impl CpuSpace<'_> {
    pub(super) fn deal(&self, hw: usize, src: &CpuVector, out: &mut [CpuVector]) -> Result<()> {
        let src = src.get();
        let per_item = self.per_item(src.len())?;
        let mut at = 0;
        for x in out {
            let x = x.get_mut()?;
            let n = self.per_item(x.len())?;
            if !n.is_multiple_of(hw) || at + n > per_item {
                return Err(Error::Runtime(format!(
                    "an output of {n} elements at plane offset {at} of {per_item}"
                )));
            }
            for (i, item) in x.chunks_mut(n.max(1)).enumerate() {
                item.copy_from_slice(&src[i * per_item + at..][..n]);
            }
            at += n;
        }
        Ok(())
    }

    /// `f(item, pixel, values)` over every pixel, `values` its `planes` entries of the output
    /// `(items, planes, h, w)`; the imaginary parts come from the second half of `values`.
    pub(super) fn pixels(
        &self,
        (planes, hw): (usize, usize),
        out: &mut [C32],
        work: usize,
        f: impl Fn(usize, usize, &mut [C32]) + Sync,
    ) -> Result<()> {
        let n = self.per_item(out.len())?;
        if n != planes * hw || hw == 0 {
            return Err(Error::Value(format!(
                "{n} elements per item, not {planes} planes of {hw}"
            )));
        }
        let t = threads_for(work.saturating_mul(out.len()), self.threads());
        let mut tasks = Vec::new();
        for (item, v) in out.chunks_mut(n).enumerate() {
            let mut runs: Vec<_> = v.chunks_mut(hw).map(|p| p.chunks_mut(RUN)).collect();
            for start in (0..hw).step_by(RUN) {
                let rows: Vec<&mut [C32]> = runs.iter_mut().filter_map(Iterator::next).collect();
                tasks.push((item, start, rows));
            }
        }
        try_for_each_owned(tasks, t, |(item, start, mut rows)| {
            let mut v = vec![C32::default(); planes];
            for k in 0..rows[0].len() {
                f(item, start + k, &mut v);
                rows.iter_mut().zip(&v).for_each(|(r, v)| r[k] = *v);
            }
            Ok(())
        })
    }
}
