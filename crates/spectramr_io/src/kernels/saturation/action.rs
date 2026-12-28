//! A cycle acting on one state: the train of [`super::series`] with its gaps, and the steady state.
//!
//! A gap is free of RF. Its transverse part is one matrix for every offset, but for a common rotation.

use super::cell::Cell;
use super::matrix::{MAX_N, Mat};
use super::series::{Full, Series, pulse};
use super::{GAMMA, Spec};
use std::f64::consts::TAU;

/// The longitudinal state, as `cell` orders it.
pub type State = [f64; MAX_N];
/// The change of a state over one cycle at which [`steady`] stops.
pub const RESIDUAL: f64 = 1e-10;

/// The free evolution of a gap: the longitudinal map, and the transverse one of an offset at the
/// water line, real parts of water and the solutes before the imaginary ones.
pub struct Gap {
    along: Mat,
    across: Mat,
}

impl Gap {
    pub fn new(cell: &Cell, spec: &Spec, free: &Mat) -> Gap {
        let m = cell.solutes + 1;
        let mut a = Mat::zero(2 * m);
        for part in [0, m] {
            a.set(part, part, -cell.r2);
            for (i, p) in cell.pools[..cell.solutes].iter().enumerate() {
                let (at, to) = (part + i + 1, p.ratio * p.rate);
                a.add(part, part, -to);
                a.set(part, at, p.rate);
                a.set(at, part, to);
                a.set(at, at, -p.rate - 1.0 / spec.solutes[i].t2_s);
                let shift = TAU * spec.solutes[i].ppm * GAMMA * spec.field_t;
                a.set(at, m - part + i + 1, if part == 0 { -shift } else { shift });
            }
        }
        Gap {
            along: free.exp(spec.gap_s),
            across: a.exp(spec.gap_s),
        }
    }

    fn pass(&self, [cos, sin]: [f64; 2], solutes: usize, u: &mut Full) {
        let (m, mut v) = (solutes + 1, [0.0; MAX_N]);
        for (part, d) in [(0, 0), (m, 1)] {
            v[part] = u.water[d];
            v[part + 1..part + m].copy_from_slice(&u.lines[d][..solutes]);
        }
        let v = self.across.on(&v);
        for i in 0..m {
            let (x, y) = (cos * v[i] - sin * v[m + i], sin * v[i] + cos * v[m + i]);
            match i {
                0 => (u.water[0], u.water[1]) = (x, y),
                i => (u.lines[0][i - 1], u.lines[1][i - 1]) = (x, y),
            }
        }
        u.along(&self.along.on(&u.state(solutes)), solutes);
    }
}

/// The longitudinal state `v` after the train of `series`, spoiled before and after it.
pub fn train(series: &Series, gap: Option<&Gap>, spec: &Spec, solutes: usize, v: &State) -> State {
    let mut u = Full::zero();
    u.along(v, solutes);
    for p in 0..spec.pulses {
        if let (true, Some(g)) = (p > 0, gap) {
            g.pass(series.frame, solutes, &mut u);
        }
        pulse(series, &spec.pulse, &mut u);
    }
    u.state(solutes)
}

/// The state `x = map(x)` (constant 1) of a cycle by conjugate residuals from `x`. They end after as
/// many cycles as there are pools, at a long repetition after a few.
pub fn steady(map: impl Fn(&State) -> State, free: usize, mut x: State) -> State {
    let dot = |a: &State, b: &State| a[..free].iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let minus = |a: &mut State, f: f64, b: &State| {
        a[..free].iter_mut().zip(b).for_each(|(a, b)| *a -= f * b);
    };
    let mut r = map(&x);
    minus(&mut r, 1.0, &x);
    r[free] = 0.0;
    let mut kept: Vec<(State, State, f64)> = Vec::with_capacity(free + 2);
    while kept.len() < free + 2 && dot(&r, &r) > RESIDUAL * RESIDUAL {
        let (mut p, mut q) = (r, r);
        minus(&mut q, 1.0, &map(&p));
        for (pj, qj, size) in &kept {
            let f = dot(&q, qj) / size;
            minus(&mut q, f, qj);
            minus(&mut p, f, pj);
        }
        let size = dot(&q, &q);
        if size == 0.0 {
            break;
        }
        let f = dot(&r, &q) / size;
        minus(&mut x, -f, &p);
        minus(&mut r, f, &q);
        kept.push((p, q, size));
    }
    x
}
