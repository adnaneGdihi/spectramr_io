//! [`Phase`] on host slices; `fit.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::{MAX_DIR, Phase};
use crate::core::error::Result;
use multiversion::multiversion;

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize, usize) -> C32>(job: &Phase, scale: &[f64], sample: F, out: &mut [C32]) {
    let n = job.directions;
    let real = |v: f64| C32::new(v as f32, 0.0);
    let mut cross = [[0.0f64; 2]; MAX_DIR];
    let mut power = 0.0;
    for c in 0..job.coils {
        let a = sample(0, c);
        let (ar, ai) = (f64::from(a.re), f64::from(a.im));
        power += ar * ar + ai * ai;
        for (d, z) in cross.iter_mut().take(n).enumerate() {
            let b = sample(d + 1, c);
            let (br, bi) = (f64::from(b.re), f64::from(b.im));
            z[0] += br * ar + bi * ai;
            z[1] += bi * ar - br * ai;
        }
    }
    let valid = cross[..n].iter().all(|z| z[0] != 0.0 || z[1] != 0.0);
    let mut speed = 0.0;
    for d in 0..n {
        let v = scale[d] * cross[d][1].atan2(cross[d][0]);
        speed += v * v;
        out[d] = real(if valid { v } else { f64::NAN });
    }
    out[n] = real(f64::from(u8::from(valid)));
    out[n + 1] = real(if valid { power.sqrt() } else { f64::NAN });
    out[n + 2] = real(if valid { speed.sqrt() } else { f64::NAN });
}

pub fn run(s: &CpuSpace, job: &Phase, scale: &[f64], y: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(y.len())?;
    let (frames, hw) = (job.directions + 1, job.h_w);
    same("series", n, frames * job.coils * hw)?;
    same("scales", scale.len(), job.directions)?;
    s.pixels(
        (job.planes(), hw),
        out,
        frames * job.coils,
        |item, px, v| {
            let data = &y[item * n..][..n];
            voxel(job, scale, |f, c| data[(f * job.coils + c) * hw + px], v);
        },
    )
}
