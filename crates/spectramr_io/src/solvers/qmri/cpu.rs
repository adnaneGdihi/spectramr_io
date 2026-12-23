//! The lane's operations on host slices; `qmri.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::{Angle, Despot, Detect, Lookup};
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

pub fn flip_angle(s: &CpuSpace, job: &Angle, y: &[C32], planes: &mut [C32]) -> Result<()> {
    let (hw, n) = (job.h_w, job.ratio);
    let items = s.per_item(planes.len()).map(|p| planes.len() / p)?;
    same("images", y.len(), items * 2 * hw)?;
    same("planes", planes.len(), items * 3 * hw)?;
    let magnitude = |z: C32| (f64::from(z.re).powi(2) + f64::from(z.im).powi(2)).sqrt();
    let threads = threads_for(32 * y.len(), s.threads());
    let tasks: Vec<_> = planes.chunks_mut(3 * hw).zip(y.chunks(2 * hw)).collect();
    try_for_each_owned(tasks, threads, |(out, y)| {
        for v in 0..hw {
            let (s1, s2) = (magnitude(y[v]), magnitude(y[hw + v]));
            let c = match n == 0.0 {
                true => s2 / (2.0 * s1),
                false => (s2 / s1 * n - 1.0) / (n - s2 / s1),
            };
            // A NaN fails every test; `s2 / s1 <= 1` also keeps the pole `r = n` out.
            let most = if n == 0.0 { 2.0 * s1 } else { s1 };
            // A second image flipped beyond the noise is past the branch.
            let (a, b) = (y[v], y[hw + v]);
            let re = f64::from(a.re) * f64::from(b.re) + f64::from(a.im) * f64::from(b.im);
            let flipped = re < 0.0 && re * re > job.power_min * (s1 * s1 + s2 * s2);
            let ok = s1 * s1 > job.power_min && s2 <= most && !flipped;
            let degrees = c.clamp(-1.0, 1.0).acos().to_degrees();
            let value = |x: f64| C32::new(if ok { x as f32 } else { f32::NAN }, 0.0);
            out[v] = value(degrees / job.nominal);
            out[hw + v] = value(degrees);
            out[2 * hw + v] = C32::new(f32::from(u8::from(ok)), 0.0);
        }
        Ok::<(), Error>(())
    })
}

pub fn lookup_uni(
    s: &CpuSpace,
    job: &Lookup,
    table: &[f64],
    y: &[C32],
    planes: &mut [C32],
) -> Result<()> {
    let (hw, n) = (job.h_w, job.entries);
    let items = s.per_item(planes.len()).map(|p| planes.len() / p)?;
    same("images", y.len(), items * 2 * hw)?;
    same("planes", planes.len(), items * 3 * hw)?;
    same("table", table.len(), 2 * n)?;
    let (uni, t1) = table.split_at(n);
    let threads = threads_for(64 * y.len(), s.threads());
    let tasks: Vec<_> = planes.chunks_mut(3 * hw).zip(y.chunks(2 * hw)).collect();
    try_for_each_owned(tasks, threads, |(out, y)| {
        for v in 0..hw {
            let (a, b) = (y[v], y[hw + v]);
            let (ar, ai) = (f64::from(a.re), f64::from(a.im));
            let (br, bi) = (f64::from(b.re), f64::from(b.im));
            let power = ar * ar + ai * ai + br * br + bi * bi;
            let u = (ar * br + ai * bi) / power;
            // A NaN fails every test.
            let ok = power > job.power_min && u < uni[0] && u > uni[n - 1];
            // The last entry above `u`.
            let mut at = 0;
            let mut step = n / 2;
            while step > 0 {
                if uni[at + step] > u {
                    at += step;
                }
                step /= 2;
            }
            let next = (at + 1).min(n - 1);
            let w = (uni[at] - u) / (uni[at] - uni[next]);
            let value = match ok {
                true => (t1[at] + w * (t1[next] - t1[at])) as f32,
                false => f32::NAN,
            };
            out[v] = C32::new(value, 0.0);
            out[hw + v] = C32::new(u as f32, 0.0);
            out[2 * hw + v] = C32::new(f32::from(u8::from(ok)), 0.0);
        }
        Ok::<(), Error>(())
    })
}

pub fn despot2(
    s: &CpuSpace,
    job: &Despot,
    angles: &[f64],
    (t1, b1): (&[f32], Option<&[f32]>),
    y: &[C32],
    planes: &mut [C32],
) -> Result<()> {
    let (hw, e, tr) = (job.h_w, job.frames, job.tr);
    let items = s.per_item(planes.len()).map(|p| planes.len() / p)?;
    same("series", y.len(), items * e * hw)?;
    same("planes", planes.len(), items * 4 * hw)?;
    same("angles", angles.len(), e)?;
    let threads = threads_for(32 * y.len(), s.threads());
    let tasks: Vec<_> = planes.chunks_mut(4 * hw).zip(y.chunks(e * hw)).collect();
    let tasks: Vec<_> = tasks.into_iter().enumerate().collect();
    try_for_each_owned(tasks, threads, |(item, (out, y))| {
        for v in 0..hw {
            let at = item * hw + v;
            let t1 = f64::from(t1[at % t1.len()]);
            let b1 = b1.map_or(1.0, |b| f64::from(b[at % b.len()]));
            let e1 = (-tr / t1).exp();
            let mut series = [(0.0, 0.0, 0.0); 64];
            let series = &mut series[..e];
            let mut n = [0.0; 5];
            let mut power = 0.0;
            let mut largest = 0.0f64;
            for (k, (p, a)) in series.iter_mut().zip(angles).enumerate() {
                let z = y[k * hw + v];
                let value = (f64::from(z.re).powi(2) + f64::from(z.im).powi(2)).sqrt();
                largest = largest.max(b1 * a);
                let (sin, cos) = (b1 * a).sin_cos();
                *p = (value, sin, cos);
                let (x, up) = (value * cos / sin, value / sin);
                for (n, w) in n.iter_mut().zip([1.0, x, x * x, up, x * up]) {
                    *n += w;
                }
                power += value * value;
            }
            let det = n[0] * n[2] - n[1] * n[1];
            let slope = (n[0] * n[4] - n[1] * n[3]) / det;
            let c = (n[3] - slope * n[1]) / n[0];
            let e2 = (e1 - slope) / (1.0 - slope * e1);
            let t2 = -tr / e2.ln();
            let r2: f64 = series
                .iter()
                .map(|&(value, sin, cos)| (value - c * sin / (1.0 - slope * cos)).powi(2))
                .sum();
            // A NaN fails every test.
            let ok = power > job.power_min
                && b1 > 0.0
                && largest < std::f64::consts::PI
                && t1 > 0.0
                && e1 < 1.0
                && det > 1e-12 * n[0] * n[2]
                && c > 0.0
                && t2 >= job.t2[0]
                && t2 <= job.t2[1]
                && t2 <= t1
                && r2 <= job.limit * power;
            let value = |x: f64| C32::new(if ok { x as f32 } else { f32::NAN }, 0.0);
            out[v] = value(t2);
            out[hw + v] = value(c * (1.0 - e1 * e2) / (1.0 - e1));
            out[2 * hw + v] = value(r2.sqrt());
            out[3 * hw + v] = C32::new(f32::from(u8::from(ok)), 0.0);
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
    // Each voxel's match and whether it is valid.
    let mut found = vec![(f64::NAN, false); items * hw];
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
            *f = (c, s.energy > energy_min[item] && c >= job.match_min);
        }
        Ok::<(), Error>(())
    })?;
    let per = (q + 4) * hw;
    for (v, &(c, passed)) in found.iter().enumerate() {
        let (item, px) = (v / hw, v % hw);
        let maps = &mut planes[item * per..][..per];
        let ok = passed && maps[(q + 2) * hw + px].re > 0.0;
        maps[(q + 1) * hw + px] = C32::new(c as f32, 0.0);
        maps[(q + 2) * hw + px] = C32::new(f32::from(u8::from(ok)), 0.0);
        if !ok {
            (0..q + 1).for_each(|p| maps[p * hw + px] = C32::new(f32::NAN, f32::NAN));
        }
    }
    Ok(())
}
