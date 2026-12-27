//! One cell: its rates, the propagators of a cycle and the magnetisation before each excitation.
//!
//! Full state: `x, y, z` of water, `x, y, z` of every solute, `z` of the bound pool, the constant 1.
//! Longitudinal state: `z` of water, of every solute, of the bound pool, the constant 1.

use super::action::{Gap, State, steady, train};
use super::matrix::{MAX_N, Mat};
use super::series::Series;
use super::{BOUND_ROWS, GAMMA, MAX_SOLUTES, Maps, Spec};
use std::f64::consts::{PI, TAU};

/// `ratio`, `rate` (pool to water, 1/s) and `R1` of a pool.
#[derive(Clone, Copy, Default)]
pub(super) struct Pool {
    pub(super) ratio: f64,
    pub(super) rate: f64,
    pub(super) r1: f64,
}

pub struct Cell {
    /// The solutes, then the bound pool.
    pub(super) pools: [Pool; MAX_SOLUTES + 1],
    pub(super) solutes: usize,
    pub(super) r1: f64,
    pub(super) r2: f64,
    /// Observed R1.
    pub(super) seen_r1: f64,
    pub(super) bound_t2_s: f64,
    /// Centre of the bound pool's line from that of water, Hz.
    pub(super) bound_hz: f64,
    /// Frequency of the water line and the share of B1+ where the cell lies: [`Cell::place`].
    pub(super) line_hz: f64,
    pub(super) b1: f64,
}

impl Cell {
    /// Cell `i`, `None` where it is empty, or the flags of [`super::refusal`].
    pub fn new(spec: &Spec, m: &Maps<'_>, i: usize) -> Result<Option<Cell>, u32> {
        let (n, solutes) = (m.pd.len(), spec.solutes.len());
        let row = |r: usize| f64::from(m.pools[r * n + i]);
        let [t1, t2, pd, ppm] = [m.t1_ms, m.t2_ms, m.pd, m.ppm].map(|v| f64::from(v[i]));
        let finite = [t1, t2, pd, ppm].iter().all(|v| v.is_finite())
            && (0..spec.field_rows())
                .all(|f| m.b0_hz[f * n + i].is_finite() && m.b1[f * n + i].is_finite());
        let pools_ok = (0..spec.rows()).all(|r| row(r).is_finite() && (r == 3 || row(r) >= 0.0));
        if !finite || !pools_ok || pd < 0.0 {
            return Err(1);
        }
        if pd == 0.0 {
            return Ok(None);
        }
        if t1 <= 0.0 || t2 <= 0.0 || (row(0) > 0.0 && row(2) <= 0.0) {
            return Err(1);
        }
        let mut pools = [Pool::default(); MAX_SOLUTES + 1];
        for (s, p) in spec.solutes.iter().enumerate() {
            pools[s] = Pool {
                ratio: row(BOUND_ROWS + 2 * s),
                rate: row(BOUND_ROWS + 2 * s + 1),
                r1: 1.0 / p.t1_s,
            };
        }
        pools[solutes] = Pool {
            ratio: row(0),
            rate: row(1),
            r1: 1.0 / spec.bound_t1_s,
        };
        let seen_r1 = 1e3 / t1;
        // The characteristic equation of the star of pools at the rate `seen_r1`, solved for R1.
        let mut r1 = seen_r1;
        for p in &pools[..=solutes] {
            let gap = p.r1 - seen_r1;
            if p.ratio * p.rate > 0.0 {
                if gap + p.rate <= 0.0 {
                    return Err(2);
                }
                r1 -= p.ratio * p.rate * gap / (gap + p.rate);
            }
        }
        if r1 <= 0.0 {
            return Err(2);
        }
        let mut cell = Cell {
            pools,
            solutes,
            r1,
            r2: 1e3 / t2,
            seen_r1,
            bound_t2_s: row(2) * 1e-6,
            bound_hz: row(3) * GAMMA * spec.field_t,
            line_hz: 0.0,
            b1: 0.0,
        };
        cell.place(spec, m, i, 0);
        Ok(Some(cell))
    }

    /// Cell `i` in row `f` of the fields.
    fn place(&mut self, spec: &Spec, m: &Maps<'_>, i: usize, f: usize) {
        let at = f * m.pd.len() + i;
        self.line_hz = f64::from(m.b0_hz[at]) + f64::from(m.ppm[i]) * GAMMA * spec.field_t;
        self.b1 = f64::from(m.b1[at]);
    }

    /// The generator of the longitudinal state without RF.
    fn free(&self) -> Mat {
        let n = self.solutes + 3;
        let mut a = Mat::zero(n);
        a.set(0, 0, -self.r1);
        a.set(0, n - 1, self.r1);
        for (i, p) in self.pools[..=self.solutes].iter().enumerate() {
            let out = p.ratio * p.rate;
            a.add(0, 0, -out);
            a.set(0, i + 1, p.rate);
            a.set(i + 1, 0, out);
            a.set(i + 1, i + 1, -(p.r1 + p.rate));
            a.set(i + 1, n - 1, p.r1 * p.ratio);
        }
        a
    }

    /// The generator of the full state under RF of `b1_ut` (nominal) at `offset_hz`.
    fn driven(&self, spec: &Spec, offset_hz: f64, b1_ut: f64) -> Mat {
        let (s, b) = (self.solutes, 3 * self.solutes + 3);
        let n = b + 2;
        let w1 = TAU * GAMMA * b1_ut * self.b1;
        let mut a = Mat::zero(n);
        let mut spin = |at: usize, detuning: f64, r2: f64, r1: f64, m0: f64| {
            a.set(at, at, -r2);
            a.set(at + 1, at + 1, -r2);
            a.set(at, at + 1, -detuning);
            a.set(at + 1, at, detuning);
            a.set(at + 1, at + 2, -w1);
            a.set(at + 2, at + 1, w1);
            a.set(at + 2, at + 2, -r1);
            a.set(at + 2, n - 1, r1 * m0);
        };
        let line = TAU * (self.line_hz - offset_hz);
        spin(0, line, self.r2, self.r1, 1.0);
        for (i, p) in self.pools[..s].iter().enumerate() {
            let shift = TAU * spec.solutes[i].ppm * GAMMA * spec.field_t;
            spin(
                3 * i + 3,
                line + shift,
                1.0 / spec.solutes[i].t2_s,
                p.r1,
                p.ratio,
            );
        }
        for (i, p) in self.pools[..s].iter().enumerate() {
            for d in 0..3 {
                let (w, at) = (d, 3 * i + 3 + d);
                a.add(w, w, -p.ratio * p.rate);
                a.set(w, at, p.rate);
                a.set(at, w, p.ratio * p.rate);
                a.add(at, at, -p.rate);
            }
        }
        let p = self.pools[s];
        let from_centre = offset_hz - self.line_hz - self.bound_hz;
        let absorbed = match p.ratio > 0.0 {
            true => PI * w1 * w1 * spec.lineshape.g(from_centre, self.bound_t2_s),
            false => 0.0,
        };
        a.add(2, 2, -p.ratio * p.rate);
        a.set(2, b, p.rate);
        a.set(b, 2, p.ratio * p.rate);
        a.set(b, b, -(p.r1 + p.rate + absorbed));
        a.set(b, n - 1, p.r1 * p.ratio);
        a
    }

    /// The longitudinal map of the train of `image`, spoiled after it.
    fn train(&self, spec: &Spec, free: &Mat, image: [f64; 2]) -> Mat {
        let [offset_ppm, b1_ut] = image;
        if b1_ut == 0.0 {
            return free.exp(spec.train_s());
        }
        let offset = offset_ppm * GAMMA * spec.field_t;
        let step = |k: usize| {
            self.driven(spec, offset, b1_ut * spec.pulse[k])
                .exp(spec.step_s)
        };
        let mut full = step(0);
        if spec.mirrored() {
            // Equal steps before and after the middle: half of the exponentials.
            let (n, mut first, mut last) = (spec.pulse.len(), full, full);
            for k in 1..n / 2 {
                let e = step(k);
                first = e.times(&first);
                last = last.times(&e);
            }
            if n % 2 == 1 {
                first = step(n / 2).times(&first);
            }
            full = last.times(&first);
        } else {
            for k in 1..spec.pulse.len() {
                full = step(k).times(&full);
            }
        }
        if spec.pulses > 1 {
            let gap = self.driven(spec, offset, 0.0).exp(spec.gap_s);
            full = full.times(&gap.times(&full).power(spec.pulses - 1));
        }
        let n = self.solutes + 3;
        let of = |i: usize| match i {
            i if i <= self.solutes => 3 * i + 2,
            i => 2 * self.solutes + 2 + i,
        };
        let mut out = Mat::zero(n);
        for i in 0..n {
            for j in 0..n {
                out.set(i, j, full.at(of(i), of(j)));
            }
        }
        out
    }

    /// The state after an excitation and the recovery from it, and the reference of the weight.
    fn cycle(&self, spec: &Spec, recovery: &Mat) -> (Mat, f64) {
        let c = (spec.flip_deg * self.b1).to_radians().cos();
        // The excitation turns water and solutes and leaves the bound pool.
        let mut excite = Mat::identity(self.solutes + 3);
        (0..=self.solutes).for_each(|i| excite.set(i, i, c));
        let e1 = (-spec.tr_s * self.seen_r1).exp();
        let reference = if spec.steady {
            (1.0 - e1) / (1.0 - c * e1)
        } else {
            1.0
        };
        (recovery.times(&excite), reference)
    }

    /// The weight of every image of cell `i`, by `acts` ([`Spec::acts`]) or by matrices.
    pub fn run(&mut self, spec: &Spec, m: &Maps<'_>, i: usize, acts: bool, out: &mut [f32]) {
        let free = self.free();
        let (delay, recovery) = (free.exp(spec.delay_s), free.exp(spec.recovery_s()));
        let n = self.solutes + 3;
        self.place(spec, m, i, spec.field(0));
        let (mut before, mut reference) = self.cycle(spec, &recovery);
        let mut state = [0.0; MAX_N];
        state[0] = 1.0;
        for (v, p) in state[1..].iter_mut().zip(&self.pools[..=self.solutes]) {
            *v = p.ratio;
        }
        state[n - 1] = 1.0;
        let gap = (acts && spec.pulses > 1).then(|| Gap::new(self, spec, &free));
        for (e, (o, image)) in out.iter_mut().zip(&spec.images).enumerate() {
            if e > 0 && !spec.steady {
                // Still that of the image before.
                state = before.on(&state);
            }
            if e > 0 && spec.field(e) != spec.field(e - 1) {
                self.place(spec, m, i, spec.field(e));
                (before, reference) = self.cycle(spec, &recovery);
            }
            if acts && image[1] > 0.0 {
                let series = Series::new(self, spec, *image);
                let ready =
                    |v: &State| delay.on(&train(&series, gap.as_ref(), spec, self.solutes, v));
                state = match spec.steady {
                    true => steady(|v| ready(&before.on(v)), n - 1, state),
                    false => ready(&state),
                };
                *o = (state[0] / reference) as f32;
                continue;
            }
            let ready = delay.times(&self.train(spec, &free, *image));
            if spec.steady {
                state = ready.times(&before).fixed_point();
            } else {
                state = ready.on(&state);
            }
            *o = (state[0] / reference) as f32;
        }
    }
}
