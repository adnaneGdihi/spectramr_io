//! The regions of `dixon_two_point` on host slices: voxels joined along the pairs whose fields
//! settle which candidate of one goes with which of the other. The maximum spanning forest of
//! those pairs is unique, since no two keys are equal, so `dixon_regions.cu` finds the same one.

use super::cpu_dixon::column_sums;
use super::maps::{Dixon, Near};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::solvers::fit::cpu_spectral::{C, size2};
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};
use multiversion::multiversion;

/// 2^32 / golden ratio, odd: equal strengths are ordered at random, so chains stay short.
const MIX: u32 = 0x9E37_79B1;
const UNMIX: u32 = 0x0E8B_2F51;
/// Fixed point of the votes, whose sums do not depend on the order.
const ONE: f64 = 4_294_967_296.0;

#[inline(always)]
fn along(a: C32, b: C32) -> f64 {
    f64::from(a.re) * f64::from(b.re) + f64::from(a.im) * f64::from(b.im)
}

#[inline(always)]
fn size(a: C32) -> f64 {
    size2([f64::from(a.re), f64::from(a.im)]).sqrt()
}

/// How much closer the phasors of two voxels come when both take the same candidate than when they
/// take different ones, from -2 to 2, times the trust in either voxel.
#[inline(always)]
fn relation(a: [C32; 2], b: [C32; 2]) -> f64 {
    let equal = along(a[0], b[0]).max(along(a[1], b[1]));
    let other = along(a[0], b[1]).max(along(a[1], b[0]));
    (equal - other) / ((size(a[0]) + Dixon::NOISE) * (size(b[0]) + Dixon::NOISE))
}

/// Strength and a number of its own of pair `edge`, 0 for a pair that settles nothing.
#[inline(always)]
fn key(k: f64, edge: u32) -> u64 {
    if k.abs() > Dixon::JOIN {
        (((k.abs() * (1u64 << 30) as f64) as u64) << 32) | u64::from(edge.wrapping_mul(MIX))
    } else {
        0
    }
}

/// The keys of the pairs with the next and second next voxel of the row and of the column.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn pairs((h, w): (usize, usize), both: &[C32], keys: &mut Vec<u64>) {
    let hw = h * w;
    let at = |v: usize| [both[v], both[hw + v]];
    for v in 0..hw {
        let (y, x) = (v / w, v % w);
        for (d, step) in [1, 2, w, 2 * w].into_iter().enumerate() {
            let inside = if d < 2 { x + step < w } else { y + d - 1 < h };
            if inside {
                let k = key(relation(at(v), at(v + step)), (4 * v + d) as u32);
                if k > 0 {
                    keys.push(k);
                }
            }
        }
    }
}

/// The root of `v` and whether `v` takes the other candidate than the root.
fn find(up: &mut [(u32, bool)], v: usize) -> (usize, bool) {
    let (mut root, mut odd) = (v, false);
    while up[root].0 as usize != root {
        odd ^= up[root].1;
        root = up[root].0 as usize;
    }
    let (mut at, mut left) = (v, odd);
    while up[at].0 as usize != root {
        let (next, step) = up[at];
        up[at] = (root as u32, left);
        left ^= step;
        at = next as usize;
    }
    (root, odd)
}

fn forest((h, w): (usize, usize), both: &[C32], out: &mut [C32]) {
    let hw = h * w;
    let mut keys = Vec::with_capacity(4 * hw);
    pairs((h, w), both, &mut keys);
    keys.sort_unstable_by(|a, b| b.cmp(a));
    let mut up: Vec<(u32, bool)> = (0..hw as u32).map(|v| (v, false)).collect();
    for k in keys {
        let edge = (k as u32).wrapping_mul(UNMIX) as usize;
        let (a, b) = (edge / 4, edge / 4 + [1, 2, w, 2 * w][edge % 4]);
        let ((ra, oa), (rb, ob)) = (find(&mut up, a), find(&mut up, b));
        if ra != rb {
            let differ = relation([both[a], both[hw + a]], [both[b], both[hw + b]]) < 0.0;
            up[ra.max(rb)] = (ra.min(rb) as u32, oa ^ ob ^ differ);
        }
    }
    for (v, o) in out.iter_mut().enumerate() {
        let (root, odd) = find(&mut up, v);
        // Bits, not numbers.
        *o = C32::new(f32::from_bits(root as u32), f32::from_bits(u32::from(odd)));
    }
}

pub fn regions(s: &CpuSpace, plane: (usize, usize), both: &[C32], out: &mut [C32]) -> Result<()> {
    let hw = plane.0 * plane.1;
    same("regions", s.per_item(out.len())?, hw)?;
    same("phasors", both.len(), 2 * out.len())?;
    let threads = threads_for(400 * out.len(), s.threads());
    let tasks: Vec<_> = out.chunks_mut(hw).zip(both.chunks(2 * hw)).collect();
    try_for_each_owned(tasks, threads, |(out, both)| {
        forest(plane, both, out);
        Ok::<(), Error>(())
    })
}

/// A voxel's vote for its first candidate and the most it could cast.
#[inline(always)]
fn vote(a: C32, b: C32, g: C, total: f64) -> (i64, i64) {
    let w = size(a);
    let k = 1.0 / (w + Dixon::NOISE);
    let d = [
        (f64::from(a.re) - f64::from(b.re)) * k,
        (f64::from(a.im) - f64::from(b.im)) * k,
    ];
    let toward = if total > 0.0 {
        (d[0] * g[0] + d[1] * g[1]) / total
    } else {
        0.0
    };
    let fixed = |x: f64| (x * ONE).round_ties_even() as i64;
    (fixed(toward), fixed(size2(d).sqrt()))
}

fn decide_item(
    (h, w): (usize, usize),
    near: Option<(usize, &[C32], &[C32])>,
    (both, regions): (&[C32], &[C32]),
    chosen: &mut [C32],
) {
    let hw = h * w;
    let of = |v: usize| {
        (
            regions[v].re.to_bits() as usize,
            regions[v].im.to_bits() != 0,
        )
    };
    let mut votes = vec![(0i64, 0i64); hw];
    let (mut sum, mut total) = (vec![[1.0, 0.0]; w], vec![[1.0, 0.0]; w]);
    for y in 0..h {
        if let Some((r, rows, totals)) = near {
            column_sums((h, w), r, rows, y, &mut sum);
            column_sums((h, w), r, totals, y, &mut total);
        }
        for x in 0..w {
            let v = y * w + x;
            let (root, odd) = of(v);
            let (toward, most) = vote(both[v], both[hw + v], sum[x], total[x][0]);
            votes[root].0 += if odd { -toward } else { toward };
            votes[root].1 += most;
        }
    }
    for (v, o) in chosen.iter_mut().enumerate() {
        let (root, odd) = of(v);
        let (sum, most) = votes[root];
        *o = if (sum.abs() as f64) <= Dixon::LEAD * most as f64 {
            C32::default()
        } else if (sum > 0) != odd {
            both[v]
        } else {
            both[hw + v]
        };
    }
}

pub fn decide(
    s: &CpuSpace,
    plane: (usize, usize),
    near: Option<Near<[C32]>>,
    (both, regions): (&[C32], &[C32]),
    chosen: &mut [C32],
) -> Result<()> {
    let hw = plane.0 * plane.1;
    same("chosen", s.per_item(chosen.len())?, hw)?;
    same("regions", regions.len(), chosen.len())?;
    same("phasors", both.len(), 2 * chosen.len())?;
    let r = near.as_ref().map_or(0, |n| n.r);
    if let Some(n) = &near {
        same("row sums", n.rows.len(), chosen.len())?;
        same("row totals", n.totals.len(), chosen.len())?;
    }
    let threads = threads_for((40 + 16 * r) * chosen.len(), s.threads());
    let tasks: Vec<_> = chosen.chunks_mut(hw).enumerate().collect();
    try_for_each_owned(tasks, threads, |(item, chosen)| {
        let at = item * hw..(item + 1) * hw;
        let near = (near.as_ref()).map(|n| (n.r, &n.rows[at.clone()], &n.totals[at.clone()]));
        let both = &both[2 * item * hw..][..2 * hw];
        decide_item(plane, near, (both, &regions[at]), chosen);
        Ok::<(), Error>(())
    })
}
