//! [`Dsc`] on host slices; `fit_dsc.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::Dsc;
use crate::core::error::Result;
use multiversion::multiversion;

/// Whether the 3-frame mean peaks `min_snr` noise deviations above the median. The noise is the
/// median second difference, which a smooth bolus hardly moves. `T >= 8`.
fn bolus(c: &[f64], min_snr: f64) -> bool {
    if min_snr <= 0.0 {
        return true;
    }
    let median = |v: &mut [f64]| {
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f64::total_cmp).1
    };
    let mut d = [0.0; super::jobs::MAX_DSC];
    let d = &mut d[..c.len() - 2];
    for (d, w) in d.iter_mut().zip(c.windows(3)) {
        *d = (w[2] - 2.0 * w[1] + w[0]).abs();
    }
    // 0.6745 is the median of |N(0, 1)|; a second difference has variance 6.
    let sigma = median(d) / (0.6745 * 6f64.sqrt());
    let peak = (c.windows(3))
        .map(|w| (w[0] + w[1] + w[2]) / 3.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut all = [0.0; super::jobs::MAX_DSC];
    let all = &mut all[..c.len()];
    all.copy_from_slice(c);
    peak - median(all) > min_snr * sigma
}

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
    if !bolus(c, job.min_snr) {
        return;
    }
    let mut r = [0.0; 2 * super::jobs::MAX_DSC];
    let r = &mut r[..lags];
    for (row, &c) in pinv.chunks(lags).zip(&*c) {
        r.iter_mut().zip(row).for_each(|(r, p)| *r += p * c);
    }
    let (mut cbf, mut at) = (f64::NEG_INFINITY, 0);
    for (lag, &r) in r.iter().enumerate() {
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
