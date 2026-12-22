//! The noise amplification of parallel imaging for a line mask (Pruessmann 1999, Eq. 13), as a
//! measurement: SENSE unfolding at the mask's outer reduction. For uneven lines it is a proxy, not
//! that mask's own amplification.

use super::measure::{Lines, lines, profiles};
use super::meta::{Limit, Look, MapView, QualityReq};
use crate::coils::alias::AliasPlan;
use crate::kernels::linalg::C64;
use crate::kernels::linalg::inv::invert;

/// Its 95th percentile over the object. NaN for a mask that is not a line mask.
pub const G_FACTOR_P95: QualityReq =
    QualityReq::new("g_factor_p95", Limit::AtMost(4.0), p95).with_maps();

/// The ridge of the unfolding, relative to its mean diagonal.
const LOAD: f64 = 1e-6;
/// Pixels below this share of the largest map power are not object.
const OBJECT: f64 = 0.5;

fn p95(l: &Look) -> f64 {
    let Some(along) = lines(l.mask, l.plane) else {
        return f64::NAN;
    };
    let (p, n) = profiles(l.mask, l.plane, along);
    let frame = |(f, p): (usize, &[f32])| {
        let r = reduction(p);
        match l.maps {
            _ if r <= 1 => 1.0,
            _ if r > l.coils => f64::INFINITY,
            Some(m) => percentile(&m, l.coils, f % m.frames, (along, r)),
            None => f64::NAN,
        }
    };
    p.chunks(n).enumerate().map(frame).fold(f64::NAN, f64::max)
}

/// The spacing of the lines outside the run through the centre, over the acquired width.
pub(super) fn reduction(p: &[f32]) -> usize {
    let at: Vec<usize> = (0..p.len()).filter(|&k| p[k] != 0.0).collect();
    let (Some(&first), Some(&last)) = (at.first(), at.last()) else {
        return 1;
    };
    let c = p.len() / 2;
    let run = |k: &mut dyn Iterator<Item = usize>| k.take_while(|&k| p[k] != 0.0).count();
    let centre = run(&mut (c..p.len())) + run(&mut (0..c).rev().filter(|_| p[c] != 0.0));
    let outside = at.len() - centre;
    if outside == 0 {
        return 1;
    }
    ((last - first + 1 - centre) as f64 / outside as f64).round() as usize
}

/// Over the first map set of `frame`.
fn percentile(m: &MapView, coils: usize, frame: usize, (along, r): (Lines, usize)) -> f64 {
    let ((h, w), hw) = (m.plane, m.plane.0 * m.plane.1);
    let maps = &m.data[frame * m.sets * coils * hw..][..coils * hw];
    let (n, across) = match along {
        Lines::AlongW => (w, h),
        Lines::AlongH => (h, w),
    };
    let s = |k: usize, line: usize, x: usize| {
        let e = match along {
            Lines::AlongW => x * w + line,
            Lines::AlongH => line * w + x,
        };
        let z = maps[k * hw + e];
        C64::new(f64::from(z.re), f64::from(z.im))
    };
    let Ok(plan) = AliasPlan::new(n, r) else {
        return f64::NAN;
    };
    let mut found: Vec<(f64, f64)> = Vec::with_capacity(across * n);
    for x in 0..across {
        for y in 0..plan.sets() {
            let set: Vec<usize> = (0..r)
                .map(|j| plan.member(y, j))
                .filter(|&k| k < n)
                .collect();
            let e: Vec<C64> = (0..coils)
                .flat_map(|k| set.iter().map(move |&line| s(k, line, x)))
                .collect();
            unfold(&e, set.len(), &mut found);
        }
    }
    let top = found.iter().fold(0.0, |m: f64, v| m.max(v.0));
    let mut g: Vec<f64> = (found.iter())
        .filter(|v| v.0 > 0.0 && v.0 >= OBJECT * top)
        .map(|v| v.1)
        .collect();
    g.sort_unstable_by(f64::total_cmp);
    g.get((g.len() * 95) / 100).copied().unwrap_or(f64::NAN)
}

/// The `(power, g)` of each of the `r` pixels that alias, from their `(coils, r)` maps `e`.
fn unfold(e: &[C64], r: usize, out: &mut Vec<(f64, f64)>) {
    let mut a = vec![C64::default(); r * r];
    for row in e.chunks(r) {
        for i in 0..r {
            for j in 0..r {
                a[i * r + j] += row[i].conj() * row[j];
            }
        }
    }
    let power: Vec<f64> = (0..r).map(|i| a[i * r + i].re).collect();
    let load = LOAD * power.iter().sum::<f64>() / r as f64;
    (0..r).for_each(|i| a[i * r + i] += if load > 0.0 { load } else { 1.0 });
    let mut inverse = vec![C64::default(); r * r];
    let solved = invert(&a, r, &mut inverse).is_ok();
    out.extend((0..r).map(|i| {
        let g2 = inverse[i * r + i].re * power[i];
        (
            power[i],
            if solved {
                g2.max(0.0).sqrt()
            } else {
                f64::INFINITY
            },
        )
    }));
}
