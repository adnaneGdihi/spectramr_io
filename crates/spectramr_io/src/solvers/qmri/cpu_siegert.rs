//! [`Siegert`] on host slices; `siegert.cu` holds the same arithmetic.

use super::maps::Siegert;
use crate::core::error::Result;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};
use multiversion::multiversion;
use std::f64::consts::TAU;

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize, usize) -> C32>(job: &Siegert, sample: F, out: &mut [C32]) {
    let (mut re, mut im, mut p0, mut p1) = (0.0, 0.0, 0.0, 0.0);
    for c in 0..job.coils {
        let (a, b) = (sample(0, c), sample(1, c));
        let (ar, ai) = (f64::from(a.re), f64::from(a.im));
        let (br, bi) = (f64::from(b.re), f64::from(b.im));
        re += ar * br + ai * bi;
        im += ai * br - ar * bi;
        p0 += ar * ar + ai * ai;
        p1 += br * br + bi * bi;
    }
    let turn = im.atan2(re);
    let low = turn <= job.phase_max - TAU;
    let phase = if low { turn + TAU } else { turn };
    // The variance of the phase is sigma^2 (p0 + p1) / |cross|^2.
    let spread = job.spread * (p0 + p1) / (re * re + im * im);
    let far = |d: f64| d > 0.0 && d * d > spread;
    // A NaN fails every test.
    let ok = p0 > job.power_min && p1 > job.power_min && far(phase) && far(TAU - phase);
    let peak = (phase / (2.0 * job.k_bs)).sqrt();
    let value = |v: f64| C32::new(if ok { v as f32 } else { f32::NAN }, 0.0);
    out[0] = value(peak / job.nominal);
    out[1] = value(peak);
    out[2] = value(phase);
    out[3] = C32::new(f32::from(u8::from(ok)), 0.0);
}

pub fn run(s: &CpuSpace, job: &Siegert, y: &[C32], planes: &mut [C32]) -> Result<()> {
    let (hw, coils) = (job.h_w, job.coils);
    let n = 2 * coils * hw;
    same("images", s.per_item(y.len())?, n)?;
    s.pixels((4, hw), planes, 8 * coils + 32, |item, v, out| {
        let y = &y[item * n..][..n];
        voxel(job, |k, c| y[(k * coils + c) * hw + v], out);
    })
}
