//! [`super::Regions`] on host slices; `backend/cuda/solvers/field_regions.cu` holds the same
//! arithmetic.

use super::cpu::lattice::{held, value};
use super::cpu::wrap;
use super::{Dims, Trust, voxels};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::solvers::forest;
use crate::solvers::space::{C32, Lead};
use crate::solvers::space_cpu::{CpuSpace, same};
use std::f64::consts::TAU;

/// Fixed point of the sums of a tree, which so do not depend on the order.
const ONE: f64 = 4_294_967_296.0;

/// The lines through a voxel's 3 x 3 x 3 block, one end of each.
const LINES: [[isize; 3]; 13] = [
    [0, 0, 1],
    [0, 1, -1],
    [0, 1, 0],
    [0, 1, 1],
    [1, -1, -1],
    [1, -1, 0],
    [1, -1, 1],
    [1, 0, -1],
    [1, 0, 0],
    [1, 0, 1],
    [1, 1, -1],
    [1, 1, 0],
    [1, 1, 1],
];

pub fn trust(
    s: &CpuSpace,
    d: Dims,
    rule: Trust,
    (z, arg): (&[C32], &mut [C32]),
    (w, lead): (&[f32], Lead),
    out: &mut [C32],
) -> Result<()> {
    let (n, plane) = (voxels(d), d[1] * d[2]);
    same("volumes", s.per_item(out.len())?, n)?;
    same("volumes", z.len(), out.len())?;
    same("volumes", arg.len(), out.len())?;
    let phi = &*arg;
    s.each(out, |i, at, chunk| {
        let (z, phi) = (&z[i * n..][..n], &phi[i * n..][..n]);
        let inside = |v: usize| {
            w[lead.at(i, v / plane) * plane + v % plane] != 0.0 && z[v] != C32::default()
        };
        for (k, out) in chunk.iter_mut().enumerate() {
            let v = at + k - i * n;
            *out = held(match rule {
                _ if !inside(v) => 0.0,
                Trust::Magnitude => {
                    let (a, b) = (f64::from(z[v].re), f64::from(z[v].im));
                    (a * a + b * b).sqrt()
                }
                Trust::SecondDifference => {
                    let q = [v / plane, v / d[2] % d[1], v % d[2]];
                    let (mut sum, mut lines) = (0.0, 0.0);
                    for line in LINES {
                        let end = |side: isize| {
                            let mut u = 0;
                            for a in 0..3 {
                                let p = q[a] as isize + side * line[a];
                                if p < 0 || p >= d[a] as isize {
                                    return None;
                                }
                                u = u * d[a] + p as usize;
                            }
                            Some(u).filter(|&u| inside(u))
                        };
                        if let (Some(a), Some(b)) = (end(-1), end(1)) {
                            let (a, m, b) = (value(phi[a]), value(phi[v]), value(phi[b]));
                            let bend = wrap(b - m) - wrap(m - a);
                            sum += bend * bend;
                            lines += 1.0;
                        }
                    }
                    if lines > 0.0 {
                        1.0 / (sum / lines).sqrt()
                    } else {
                        1.0 / TAU
                    }
                }
            });
        }
    })?;
    s.each(arg, |_, at, chunk| {
        for (k, a) in chunk.iter_mut().enumerate() {
            if value(out[at + k]) == 0.0 {
                *a = held(f64::NAN);
            }
        }
    })
}

/// The number of the voxel after `a` less that of `a`: the difference of their phases, unwrapped,
/// lies within half a turn.
fn step(a: f64, b: f64) -> i32 {
    let d = b - a;
    i32::from(d < -TAU / 2.0) - i32::from(d > TAU / 2.0)
}

/// The strides of the axes, from the last one.
fn strides(d: Dims) -> [usize; 3] {
    [1, d[2], d[1] * d[2]]
}

/// The axis, from the last one, and the voxel of each next neighbour of `v`.
fn next(d: Dims, v: usize) -> impl Iterator<Item = (usize, usize)> {
    (strides(d).into_iter().enumerate())
        .filter(move |&(a, stride)| v / stride % d[2 - a] + 1 < d[2 - a])
        .map(move |(a, stride)| (a, v + stride))
}

pub fn forest(
    s: &CpuSpace,
    d: Dims,
    (trust, phi): (&[C32], &[C32]),
    out: &mut [C32],
) -> Result<()> {
    let n = voxels(d);
    same("volumes", s.per_item(out.len())?, n)?;
    same("volumes", trust.len(), out.len())?;
    same("volumes", phi.len(), out.len())?;
    let threads = threads_for(400 * out.len(), s.threads());
    let tasks: Vec<_> = out.chunks_mut(n).enumerate().collect();
    try_for_each_owned(tasks, threads, |(i, out)| {
        let (trust, phi) = (&trust[i * n..][..n], &phi[i * n..][..n]);
        let mut keys = Vec::with_capacity(3 * n);
        for v in 0..n {
            let at = value(trust[v]);
            if at == 0.0 {
                continue;
            }
            for (a, u) in next(d, v) {
                let to = value(trust[u]);
                if to > 0.0 {
                    // The bits of a positive float are in the order of its values.
                    let strength = ((at + to) as f32).to_bits().max(1);
                    keys.push(forest::key(strength, (3 * v + a) as u32));
                }
            }
        }
        let ends = |e: u32| (e as usize / 3, e as usize / 3 + strides(d)[e as usize % 3]);
        forest::join(keys, ends, |a, b| step(value(phi[a]), value(phi[b])), out);
        Ok::<(), Error>(())
    })
}

pub fn turn(
    s: &CpuSpace,
    d: Dims,
    (trust, phi, forest): (&[C32], &[C32], &[C32]),
    (roots, breaks): (&mut [C32], &mut [C32]),
    out: &mut [C32],
) -> Result<()> {
    let n = voxels(d);
    same("volumes", s.per_item(out.len())?, n)?;
    for x in [trust, phi, forest, &*roots, &*breaks] {
        same("volumes", x.len(), out.len())?;
    }
    let threads = threads_for(16 * out.len(), s.threads());
    let tasks: Vec<_> = out
        .chunks_mut(n)
        .zip(roots.chunks_mut(n).zip(breaks.chunks_mut(n)))
        .enumerate()
        .collect();
    try_for_each_owned(tasks, threads, |(i, (out, (roots, breaks)))| {
        let of = i * n..(i + 1) * n;
        let (trust, phi, forest) = (&trust[of.clone()], &phi[of.clone()], &forest[of]);
        // The phases in fixed point, the turns and the voxels of each tree, at its root.
        let mut sums = vec![(0i64, 0i64, 0i64); n];
        for (v, &phase) in phi.iter().enumerate() {
            let (root, k) = forest::of(forest, v);
            let sum = &mut sums[root];
            sum.0 += (value(phase) * ONE).round_ties_even() as i64;
            sum.1 += i64::from(k);
            sum.2 += 1;
        }
        for v in 0..n {
            let (root, k) = forest::of(forest, v);
            let inside = value(trust[v]) > 0.0;
            let (phase, turns, count) = sums[root];
            let mean = (phase as f64 / ONE / TAU + turns as f64) / count as f64;
            let theta = value(phi[v]) + TAU * (f64::from(k) - mean.round_ties_even());
            out[v] = C32::new(if inside { theta as f32 } else { 0.0 }, 0.0);
            roots[v] = C32::new(f32::from(u8::from(inside && root == v)), 0.0);
            // Neighbours of the region share a tree.
            let broken = |u: usize| {
                let turn = step(value(phi[v]), value(phi[u]));
                value(trust[u]) > 0.0 && forest::of(forest, u).1.wrapping_sub(k) != turn
            };
            let count = next(d, v).filter(|&(_, u)| inside && broken(u)).count();
            breaks[v] = C32::new(count as f32, 0.0);
        }
        Ok::<(), Error>(())
    })
}
