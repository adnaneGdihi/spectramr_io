//! The lane's operations on host slices; `qmri.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::Detect;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use multiversion::multiversion;

/// Pixels one task takes.
const RUN: usize = 1024;

pub fn synthesize(
    s: &CpuSpace,
    hw: usize,
    dictionary: &[C32],
    planes: &[C32],
    x: &mut [C32],
) -> Result<()> {
    let items = s.per_item(x.len()).map(|n| x.len() / n)?;
    let (t, per) = (x.len() / (items * hw), planes.len() / items);
    same("synthesis", x.len(), items * t * hw)?;
    same("match planes", planes.len(), items * 5 * hw)?;
    // Each voxel's atom row and amplitude, 0 where it has none.
    let picked: Vec<(usize, C32)> = planes
        .chunks_exact(per)
        .flat_map(|p| {
            (0..hw).map(move |v| match p[3 * hw + v].re > 0.0 {
                true => (p[v].re as usize * t, p[hw + v]),
                false => (0, C32::default()),
            })
        })
        .collect();
    if picked.iter().any(|&(at, _)| at + t > dictionary.len()) {
        return Err(Error::Runtime(
            "a match named an atom past the dictionary".into(),
        ));
    }
    let threads = threads_for(8 * x.len(), s.threads());
    let tasks: Vec<_> = x.chunks_mut(hw).enumerate().collect();
    try_for_each_owned(tasks, threads, |(k, plane)| {
        let (item, e) = (k / t, k % t);
        for (z, &(at, m0)) in plane.iter_mut().zip(&picked[item * hw..]) {
            *z = m0 * dictionary[at + e];
        }
        Ok::<(), Error>(())
    })
}

/// Sums over `t` of one voxel.
#[derive(Clone, Copy, Default)]
struct Sums {
    energy: f64,
    xz: (f64, f64),
    xx: f64,
    zz: f64,
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add(x: &[C32], z: &[C32], power: &[f32], sums: &mut [Sums]) {
    for (((s, x), z), &p) in sums.iter_mut().zip(x).zip(z).zip(power) {
        let (a, b) = (f64::from(x.re), f64::from(x.im));
        let (c, d) = (f64::from(z.re), f64::from(z.im));
        let own = a * a + b * b;
        s.energy += f64::from(p) * own;
        s.xx += own;
        s.zz += c * c + d * d;
        s.xz.0 += a * c + b * d;
        s.xz.1 += a * d - b * c;
    }
}

pub fn detect(
    s: &CpuSpace,
    job: &Detect,
    (x, z): (&[C32], &[C32]),
    maps: Option<&[C32]>,
    energy_min: &[f64],
    planes: &mut [C32],
) -> Result<()> {
    let (t, hw, q, items) = (job.frames, job.h_w, job.columns, energy_min.len());
    same("series", x.len(), items * t * hw)?;
    same("data-consistent series", z.len(), x.len())?;
    same("planes", planes.len(), items * (q + 4) * hw)?;
    // `||S(r)||^2` of each plane of the maps.
    let coil: Option<Vec<f32>> = maps.map(|m| {
        m.chunks_exact(job.coils * hw)
            .flat_map(|c| {
                (0..hw).map(move |v| c.iter().skip(v).step_by(hw).map(|s| s.norm_sqr()).sum())
            })
            .collect()
    });
    if let Some(c) = &coil {
        same("maps", c.len(), job.maps.0 * job.maps.1 * hw)?;
    }
    let one = vec![1.0f32; hw];
    let mut found = vec![f64::NAN; items * hw];
    let threads = threads_for(8 * x.len(), s.threads());
    let tasks: Vec<_> = found.chunks_mut(RUN.min(hw)).enumerate().collect();
    let runs = hw.div_ceil(RUN.min(hw));
    try_for_each_owned(tasks, threads, |(k, found)| {
        let (item, p0) = (k / runs, (k % runs) * RUN.min(hw));
        let n = found.len();
        let mut sums = vec![Sums::default(); n];
        for e in 0..t {
            let at = (item * t + e) * hw + p0;
            let power = match &coil {
                Some(c) => {
                    let lead = (item % job.maps.0) * job.maps.1 + e % job.maps.1;
                    &c[lead * hw + p0..][..n]
                }
                None => &one[..n],
            };
            add(&x[at..][..n], &z[at..][..n], power, &mut sums);
        }
        for (f, s) in found.iter_mut().zip(&sums) {
            let c = (s.xz.0 * s.xz.0 + s.xz.1 * s.xz.1).sqrt() / (s.xx * s.zz).sqrt();
            // A NaN fails both tests.
            if s.energy > energy_min[item] && c >= job.match_min {
                *f = c;
            }
        }
        Ok::<(), Error>(())
    })?;
    let per = (q + 4) * hw;
    for (v, &c) in found.iter().enumerate() {
        let (item, px) = (v / hw, v % hw);
        let maps = &mut planes[item * per..][..per];
        let ok = !c.is_nan() && maps[(q + 2) * hw + px].re > 0.0;
        let value = if ok { c as f32 } else { f32::NAN };
        maps[(q + 1) * hw + px] = C32::new(value, 0.0);
        maps[(q + 2) * hw + px] = C32::new(f32::from(u8::from(ok)), 0.0);
        if !ok {
            (0..q + 1).for_each(|p| maps[p * hw + px] = C32::new(f32::NAN, f32::NAN));
        }
    }
    Ok(())
}
