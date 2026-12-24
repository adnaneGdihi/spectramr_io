//! The two-point Dixon steps on host slices; `dixon.cu` holds the same arithmetic.

use super::maps::Dixon;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::solvers::fit::cpu_spectral::{C, mul, size2};
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};
use multiversion::multiversion;

#[inline(always)]
fn wide(z: C32, gain: f64) -> C {
    [f64::from(z.re) * gain, f64::from(z.im) * gain]
}

/// `a / |a|`, 0 for 0.
#[inline(always)]
fn unit(a: C) -> C {
    let n = size2(a).sqrt();
    let k = if n > 0.0 { 1.0 / n } else { 0.0 };
    [a[0] * k, a[1] * k]
}

/// How far the wrong phasor of pure water and of pure fat lies from the right one, rad, the
/// smaller.
pub(super) fn apart(t: &[f64]) -> f64 {
    let alone = [[1.0, 0.0, 1.0, 0.0], [t[0], t[1], t[2], t[3]]];
    let gap = |c: [f64; 4]| {
        let (s1, s2) = (
            C32::new(c[0] as f32, c[1] as f32),
            C32::new(c[2] as f32, c[3] as f32),
        );
        let ungained = [t[0], t[1], t[2], t[3], 1.0, 1.0];
        voxel(&ungained, 1.0, s1, s2).map(|u| f64::from(u.arg()).abs())
    };
    alone
        .map(|c| gap(c)[0].max(gap(c)[1]))
        .into_iter()
        .fold(f64::INFINITY, f64::min)
}

/// Both weighted phasors of one voxel.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel(t: &[f64], per_noise: f64, s1: C32, s2: C32) -> [C32; 2] {
    let (s1, s2) = (wide(s1, t[4]), wide(s2, t[5]));
    let (p1, p2) = (size2(s1), size2(s2));
    let (d1, d2) = (size2([t[0], t[1]]), size2([t[2], t[3]]));
    // With x = W^2, y = F^2, z = W F: |s_n|^2 = x + 2 Re(c_n) z + |c_n|^2 y, z and x linear in y.
    let q = 0.5 / (t[0] - t[2]);
    let (z0, z1) = ((p1 - p2) * q, (d2 - d1) * q);
    let (x0, x1) = (p1 - 2.0 * t[0] * z0, -d1 - 2.0 * t[0] * z1);
    // x y = z^2.
    let (a, b, c) = (z1 * z1 - x1, 2.0 * z0 * z1 - x0, z0 * z0);
    let root = (b * b - 4.0 * a * c).max(0.0).sqrt();
    let cross = mul(s2, [s1[0], -s1[1]]);
    let weight = ((p1 * p2).sqrt() * per_noise).min(1e30);
    let one = |sign: f64| {
        let y = ((sign * root - b) / (2.0 * a)).max(0.0);
        let x = (x0 + x1 * y).max(0.0);
        let (w, f) = (x.sqrt(), y.sqrt());
        let m1 = [w + f * t[0], f * t[1]];
        let m2 = [w + f * t[2], f * t[3]];
        // P2 conj(P1) = S2 conj(S1) / (m2 conj(m1)), of unit size.
        let u = unit(mul(cross, mul([m2[0], -m2[1]], m1)));
        C32::new((weight * u[0]) as f32, (weight * u[1]) as f32)
    };
    [one(1.0), one(-1.0)]
}

pub fn phasors(
    s: &CpuSpace,
    job: &Dixon,
    table: &[f64],
    y: &[C32],
    (both, sizes): (&mut [C32], &mut [C32]),
) -> Result<()> {
    let hw = job.h * job.w;
    same("series", s.per_item(y.len())?, 2 * hw)?;
    same("sizes", s.per_item(sizes.len())?, hw)?;
    same("table", table.len(), Dixon::TABLE)?;
    let per_noise = 1.0 / job.power_min;
    s.pixels((2, hw), both, 32, |item, v, out| {
        let y = &y[item * 2 * hw..][..2 * hw];
        out.copy_from_slice(&voxel(table, per_noise, y[v], y[hw + v]));
    })?;
    for (sizes, both) in sizes.chunks_exact_mut(hw).zip(both.chunks_exact(2 * hw)) {
        for (n, a) in sizes.iter_mut().zip(both) {
            *n = C32::new(size2(wide(*a, 1.0)).sqrt() as f32, 0.0);
        }
    }
    Ok(())
}

/// `acc += x`, over complex numbers.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add(acc: &mut [C], x: &[C32]) {
    for (a, x) in acc.iter_mut().zip(x) {
        a[0] += f64::from(x.re);
        a[1] += f64::from(x.im);
    }
}

pub fn row_sums(
    s: &CpuSpace,
    (h, w): (usize, usize),
    r: usize,
    x: &[C32],
    out: &mut [C32],
) -> Result<()> {
    same("window rows", s.per_item(x.len())?, h * w)?;
    same("row sums", out.len(), x.len())?;
    let threads = threads_for(8 * x.len() * (2 * r + 1), s.threads());
    let tasks: Vec<_> = out.chunks_mut(w).zip(x.chunks(w)).collect();
    try_for_each_owned(tasks, threads, |(out, x)| {
        let mut acc = vec![[0.0f64; 2]; w];
        for t in 0..=2 * r {
            // Column v takes x[v + t - r].
            let (from, skip) = (t.saturating_sub(r).min(w), r.saturating_sub(t).min(w));
            add(&mut acc[skip..], &x[from..]);
        }
        for (o, a) in out.iter_mut().zip(&acc) {
            *o = C32::new(a[0] as f32, a[1] as f32);
        }
        Ok::<(), Error>(())
    })
}

/// The sums of `rows`, one item, over `2 r + 1` pixels of each column, at row `y`.
pub(super) fn column_sums((h, w): (usize, usize), r: usize, rows: &[C32], y: usize, acc: &mut [C]) {
    acc.fill([0.0; 2]);
    for k in y.saturating_sub(r)..(y + r + 1).min(h) {
        add(acc, &rows[k * w..][..w]);
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn pick(near: &[C], a: &[C32], b: &[C32], out: &mut [C32]) {
    for (((o, g), a), b) in out.iter_mut().zip(near).zip(a).zip(b) {
        let along = |z: &C32| f64::from(z.re) * g[0] + f64::from(z.im) * g[1];
        let (first, some) = (along(a) >= along(b), size2(*g) > 0.0);
        let pick = |a: f32, b: f32| if some { if first { a } else { b } } else { 0.0 };
        o.re = pick(a.re, b.re);
        o.im = pick(a.im, b.im);
    }
}

pub fn choose(
    s: &CpuSpace,
    (h, w): (usize, usize),
    r: usize,
    (both, rows): (&[C32], &[C32]),
    chosen: &mut [C32],
) -> Result<()> {
    let hw = h * w;
    same("chosen", s.per_item(chosen.len())?, hw)?;
    same("row sums", rows.len(), chosen.len())?;
    same("phasors", both.len(), 2 * chosen.len())?;
    let threads = threads_for(8 * rows.len() * (2 * r + 1), s.threads());
    let tasks: Vec<_> = chosen.chunks_mut(w).enumerate().collect();
    try_for_each_owned(tasks, threads, |(k, out)| {
        let (item, y) = (k / h, k % h);
        let mut near = vec![[0.0f64; 2]; w];
        column_sums((h, w), r, &rows[item * hw..][..hw], y, &mut near);
        let both = &both[item * 2 * hw..][..2 * hw];
        pick(&near, &both[y * w..][..w], &both[hw + y * w..][..w], out);
        Ok::<(), Error>(())
    })
}

/// The planes of [`Dixon::PLANES`] of one voxel.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn solve(job: &Dixon, t: &[f64], (s1, s2): (C32, C32), own: C32, near: C, out: &mut [C32]) {
    let raw = size2(wide(s1, 1.0)) + size2(wide(s2, 1.0));
    let (s1, s2) = (wide(s1, t[4]), wide(s2, t[5]));
    let g = unit(near);
    let back = mul(s2, [g[0], -g[1]]);
    let (d, r) = (
        [t[2] - t[0], t[3] - t[1]],
        [back[0] - s1[0], back[1] - s1[1]],
    );
    let k = 1.0 / size2(d);
    let fat = mul(r, [d[0] * k, -d[1] * k]);
    let turned = mul([t[0], t[1]], fat);
    let water = [s1[0] - turned[0], s1[1] - turned[1]];
    let u = unit(wide(own, 1.0));
    let (p1, p2) = (size2(s1), size2(s2));
    let off = p1.min(p2) * size2([u[0] - g[0], u[1] - g[1]]);
    // A NaN fails every test.
    let ok = raw > job.power_min
        && size2(near) > 0.0
        && off <= job.limit * 0.5 * (p1 + p2) + job.power_min * t[4].max(t[5]).powi(2);
    let (w, f) = (size2(water).sqrt(), size2(fat).sqrt());
    let at = |v: f64| if ok { v as f32 } else { f32::NAN };
    out[0] = C32::new(at(water[0]), at(water[1]));
    out[1] = C32::new(at(fat[0]), at(fat[1]));
    out[2] = C32::new(at(f / (w + f)), 0.0);
    out[3] = C32::new(at(g[1].atan2(g[0]) * t[6]), 0.0);
    out[4] = C32::new(f32::from(u8::from(ok)), 0.0);
}

pub fn separate(
    s: &CpuSpace,
    job: &Dixon,
    table: &[f64],
    r: usize,
    (y, chosen, rows): (&[C32], &[C32], &[C32]),
    planes: &mut [C32],
) -> Result<()> {
    let (h, w, hw) = (job.h, job.w, job.h * job.w);
    same("series", s.per_item(y.len())?, 2 * hw)?;
    same("row sums", s.per_item(rows.len())?, hw)?;
    same("chosen", chosen.len(), rows.len())?;
    let threads = threads_for(8 * rows.len() * (2 * r + 1), s.threads());
    let mut near = vec![[0.0f64; 2]; rows.len()];
    let tasks: Vec<_> = near.chunks_mut(w).enumerate().collect();
    try_for_each_owned(tasks, threads, |(k, acc)| {
        column_sums((h, w), r, &rows[k / h * hw..][..hw], k % h, acc);
        Ok::<(), Error>(())
    })?;
    s.pixels((Dixon::PLANES, hw), planes, 64, |item, v, out| {
        let y = &y[item * 2 * hw..][..2 * hw];
        let at = item * hw + v;
        solve(job, table, (y[v], y[hw + v]), chosen[at], near[at], out);
    })
}
