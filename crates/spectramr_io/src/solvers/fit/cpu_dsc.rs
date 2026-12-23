//! [`Dsc`] on host slices; `fit_dsc.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::Dsc;
use crate::core::error::Result;
use multiversion::multiversion;

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize) -> C32>(job: &Dsc, table: &[f64], sample: F, out: &mut [C32]) {
    let (e, lags) = (job.e, job.lags);
    let (pinv, aif) = table.split_at(lags * e);
    let mut c = [0.0; super::jobs::MAX_DSC];
    let c = &mut c[..e];
    for (k, c) in c.iter_mut().enumerate() {
        *c = f64::from(sample(k).re);
    }
    out.fill(C32::new(f32::NAN, f32::NAN));
    out[4] = C32::default();
    let (mut cbf, mut at) = (f64::NEG_INFINITY, 0);
    for (lag, row) in pinv.chunks(e).enumerate() {
        let r: f64 = row.iter().zip(&*c).map(|(p, c)| p * c).sum();
        if r > cbf {
            (cbf, at) = (r, lag);
        }
    }
    // Uniform time: the ratio of the trapezoid integrals.
    let area = |v: &[f64]| v.iter().sum::<f64>() - 0.5 * (v[0] + v[e - 1]);
    let cbv = area(c) / area(aif);
    if !(cbf > 0.0 && cbv > 0.0 && cbf.is_finite() && cbv.is_finite()) {
        return;
    }
    // The upper half of a block-circulant system holds the bolus that arrives early.
    let lag = if at < e {
        at as f64
    } else {
        at as f64 - lags as f64
    };
    let real = |v: f64| C32::new(v as f32, 0.0);
    out.copy_from_slice(&[
        real(cbf),
        real(cbv),
        real(cbv / cbf),
        real(lag * job.dt),
        real(1.0),
    ]);
}

pub fn run(s: &CpuSpace, job: &Dsc, table: &[f64], y: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(y.len())?;
    same("series", n, job.e * job.h_w)?;
    same("table", table.len(), job.table_len())?;
    s.pixels(
        (Dsc::PLANES, job.h_w),
        out,
        job.lags * job.e,
        |item, px, v| {
            let series = &y[item * n..][..n];
            voxel(job, table, |k| series[k * job.h_w + px], v);
        },
    )
}
