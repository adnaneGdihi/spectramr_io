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

/// Over the first map set of `frame`. The Gram matrices of a run of alias sets that is contiguous in
/// memory are summed together, coil by coil, so the maps are read in their own order.
fn percentile(m: &MapView, coils: usize, frame: usize, (along, r): (Lines, usize)) -> f64 {
    let ((h, w), hw) = (m.plane, m.plane.0 * m.plane.1);
    let maps = &m.data[frame * m.sets * coils * hw..][..coils * hw];
    let n = if along == Lines::AlongW { w } else { h };
    let Ok(plan) = AliasPlan::new(n, r) else {
        return f64::NAN;
    };
    // Rows of the plane that start a run, its length, and the elements to a run's next member.
    let (rows, len, step) = match along {
        Lines::AlongW => (h, plan.sets(), plan.sets()),
        Lines::AlongH => (plan.sets(), w, plan.sets() * w),
    };
    let mut found: Vec<(f64, f64)> = Vec::with_capacity(hw);
    let mut sums = vec![C64::default(); r * r * len];
    let mut one = Unfold::new(r);
    for row in 0..rows {
        // Member j of the run, cut where the padded lines begin.
        let member = |j: usize| {
            let end = if along == Lines::AlongW {
                row * w + w
            } else {
                hw
            };
            let at = (row * w + j * step).min(end);
            at..(at + len).min(end)
        };
        sums.fill(C64::default());
        for map in maps.chunks(hw) {
            for i in 0..r {
                for j in i..r {
                    let out = &mut sums[(i * r + j) * len..][..len];
                    for ((o, a), b) in out.iter_mut().zip(&map[member(i)]).zip(&map[member(j)]) {
                        let (ar, ai) = (f64::from(a.re), f64::from(a.im));
                        let (br, bi) = (f64::from(b.re), f64::from(b.im));
                        o.re += ar * br + ai * bi;
                        o.im += ar * bi - ai * br;
                    }
                }
            }
        }
        for k in 0..len {
            let held = (0..r).take_while(|&j| member(j).len() > k).count();
            one.run(|i, j| sums[(i * r + j) * len + k], held, &mut found);
        }
    }
    let top = found.iter().fold(0.0, |m: f64, v| m.max(v.0));
    let mut g: Vec<f64> = (found.iter())
        .filter(|v| v.0 > 0.0 && v.0 >= OBJECT * top)
        .map(|v| v.1)
        .collect();
    let at = (g.len() * 95) / 100;
    if at >= g.len() {
        return f64::NAN;
    }
    *g.select_nth_unstable_by(at, f64::total_cmp).1
}

/// The unfolding of one alias set, with its room.
struct Unfold {
    a: Vec<C64>,
    inverse: Vec<C64>,
}

impl Unfold {
    fn new(r: usize) -> Self {
        let zero = || vec![C64::default(); r * r];
        Unfold {
            a: zero(),
            inverse: zero(),
        }
    }

    /// Appends the `(power, g)` of each of the `r` pixels that alias, `of(i, j)` with `i <= j` the
    /// upper half of their maps' Gram matrix.
    fn run(&mut self, of: impl Fn(usize, usize) -> C64, r: usize, out: &mut Vec<(f64, f64)>) {
        let (a, inverse) = (&mut self.a[..r * r], &mut self.inverse[..r * r]);
        for i in 0..r {
            for j in i..r {
                let v = of(i, j);
                a[j * r + i] = v.conj();
                a[i * r + j] = v;
            }
        }
        let load = LOAD * (0..r).map(|i| a[i * r + i].re).sum::<f64>() / r as f64;
        let load = if load > 0.0 { load } else { 1.0 };
        (0..r).for_each(|i| a[i * r + i] += load);
        let solved = invert(a, r, inverse).is_ok();
        out.extend((0..r).map(|i| {
            let power = of(i, i).re;
            let g2 = inverse[i * r + i].re * power;
            let g = if solved {
                g2.max(0.0).sqrt()
            } else {
                f64::INFINITY
            };
            (power, g)
        }));
    }
}
