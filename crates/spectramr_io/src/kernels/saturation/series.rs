//! One step of a shaped pulse acting on one state, without forming its matrix.
//!
//! The pools meet in water alone, so the generator acts in a time linear in the solutes. A step of
//! length `h` is the Chebyshev series `exp(h A) u = sum c_k U_k`, `U_{k+1} = 2 M U_k + U_{k-1}`,
//! `M = (A - centre) / span`, `c_k = (2 - [k = 0]) exp(h centre) J_k(h span)`. In the variables that
//! make the exchange symmetric (each pool over the root of its ratio) the numerical range of `A` lies
//! in the box `[-2a, 0] x [-w, w] i`, on which `|U_k| <= r^k`: the terms left out are below
//! [`TRAIN_ERROR`] for the train, and no step increases an error.

use super::action::State;
use super::cell::Cell;
use super::matrix::MAX_N;
use super::{GAMMA, MAX_SOLUTES, Spec};
use multiversion::multiversion;
use std::f64::consts::{PI, TAU};

/// What the series of one train may leave out, of the equilibrium magnetisation of water.
pub const TRAIN_ERROR: f64 = 1e-9;
/// Orders of the series, and the longest `h span` it is used for.
pub const ORDERS: usize = 160;
pub const MOST_TURN: f64 = 48.0;
/// The largest exponent by which the terms of the series may exceed their sum.
const MOST_CANCEL: f64 = 8.0;

type Line = [f64; MAX_SOLUTES];

/// `x, y, z` of water, the bound pool, the constant, `x, y, z` of the solutes.
#[derive(Clone, Copy)]
pub struct Full {
    pub water: [f64; 3],
    bound: f64,
    one: f64,
    pub lines: [Line; 3],
}

/// `2 M` for one offset, but for the terms of the RF field.
pub struct Series {
    /// Solutes, up to a multiple of four.
    wide: usize,
    scale: f64,
    water: [f64; 2],
    turn: f64,
    bound: f64,
    one: f64,
    to_bound: f64,
    from_bound: f64,
    source: [f64; 2],
    across: Line,
    along: Line,
    turns: Line,
    to: Line,
    from: Line,
    sources: Line,
    /// RF absorption of the bound pool over the squared field in rad/s.
    absorbs: f64,
    /// Amplitude 1 of the pulse, rad/s.
    field: f64,
    coefficients: [f64; ORDERS],
    orders: usize,
    parts: usize,
    /// Rotation of the frame over a gap: cosine and sine.
    pub frame: [f64; 2],
}

/// `c_k` of `exp(h A)` up to the order that leaves out less than `error`.
fn chebyshev(turn: f64, damp: f64, reach: f64, error: f64, c: &mut [f64; ORDERS]) -> usize {
    // Miller's recurrence downwards, normalised by J_0 + 2 (J_2 + J_4 + ..) = 1.
    let x = turn.max(1e-6);
    let (mut above, mut here) = (0.0, 1e-200);
    let mut sum = 0.0;
    for k in (0..ORDERS).rev() {
        c[k] = here;
        sum += if k == 0 {
            here
        } else {
            f64::from(u8::from(k % 2 == 0)) * 2.0 * here
        };
        let below = 2.0 * k as f64 / x * here - above;
        (above, here) = (here, below);
        if here.abs() > 1e150 {
            c[k..].iter_mut().for_each(|v| *v *= 1e-250);
            (above, here, sum) = (above * 1e-250, here * 1e-250, sum * 1e-250);
        }
    }
    let scale = (-damp).exp() / sum;
    c.iter_mut().for_each(|v| *v *= 2.0 * scale);
    c[0] *= 0.5;
    let mut last = ORDERS;
    let mut left = 0.0;
    while last > 2 {
        left += c[last - 1].abs() * reach.powi(last as i32 - 1);
        if left > error {
            break;
        }
        last -= 1;
    }
    last
}

impl Series {
    pub fn new(cell: &Cell, spec: &Spec, [offset_ppm, b1_ut]: [f64; 2]) -> Series {
        let offset_hz = offset_ppm * GAMMA * spec.field_t;
        let line = TAU * (cell.line_hz - offset_hz);
        let field = TAU * GAMMA * b1_ut * cell.b1;
        let peak = field.abs() * spec.pulse.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let (s, solutes) = (cell.solutes, &spec.solutes);
        let b = cell.pools[s];
        let absorbs = match b.ratio > 0.0 {
            true => {
                let from_centre = offset_hz - cell.line_hz - cell.bound_hz;
                PI * spec.lineshape.g(from_centre, cell.bound_t2_s)
            }
            false => 0.0,
        };
        let shift = |i: usize| line + TAU * solutes[i].ppm * GAMMA * spec.field_t;
        // The box: decay of the fastest pool with its exchange, and the fastest rotation.
        let given: f64 = cell.pools[..=s].iter().map(|p| p.ratio * p.rate).sum();
        let mixed: f64 = cell.pools[..=s]
            .iter()
            .map(|p| p.ratio.sqrt() * p.rate)
            .sum();
        let mut decay = cell.r2.max(cell.r1) + given + mixed;
        decay = decay.max(b.r1 + b.rate * (1.0 + b.ratio.sqrt()) + absorbs * peak * peak);
        let mut span = line.abs();
        let mut source = cell.r1 + b.r1 * b.ratio.sqrt();
        for (i, p) in cell.pools[..s].iter().enumerate() {
            let own = p.r1.max(1.0 / solutes[i].t2_s);
            decay = decay.max(own + p.rate * (1.0 + p.ratio.sqrt()));
            span = span.max(shift(i).abs());
            source += p.r1 * p.ratio.sqrt();
        }
        // The constant widens the range by half of what it feeds.
        let damp = 0.5 * (decay + source);
        let high = span.hypot(peak) + 0.5 * source;
        let span = high.max(damp);
        // r of the corner of the box: |m + sqrt(m^2 + 1)|, m = (damp + i high) / span.
        let (p, q) = (damp / span, high / span);
        let (u, v) = (p * p - q * q + 1.0, 2.0 * p * q);
        let size = u.hypot(v);
        let (re, im) = (
            (0.5 * (size + u)).max(0.0).sqrt(),
            (0.5 * (size - u)).max(0.0).sqrt(),
        );
        let reach = (p + re).hypot(q + im);
        let excess = 0.5 * (reach - 1.0 / reach) * span - damp;
        let h = spec.step_s;
        let parts = (h * span / MOST_TURN)
            .max(h * excess / MOST_CANCEL)
            .ceil()
            .max(1.0);
        let steps = (spec.pulses * spec.pulse.len()) as f64 * parts;
        let mut coefficients = [0.0; ORDERS];
        let part = h / parts;
        let orders = chebyshev(
            part * span,
            part * damp,
            reach,
            TRAIN_ERROR / steps,
            &mut coefficients,
        );
        let scale = 2.0 / span;
        let of = |f: &dyn Fn(usize) -> f64| -> Line {
            std::array::from_fn(|i| if i < s { scale * f(i) } else { 0.0 })
        };
        let pools = &cell.pools;
        let (sin, cos) = (line * spec.gap_s).sin_cos();
        Series {
            wide: s.next_multiple_of(4),
            scale,
            water: [
                scale * (damp - cell.r2 - given + b.ratio * b.rate),
                scale * (damp - cell.r1 - given),
            ],
            turn: scale * line,
            bound: scale * (damp - b.r1 - b.rate),
            one: scale * damp,
            to_bound: scale * b.ratio * b.rate,
            from_bound: scale * b.rate,
            source: [scale * cell.r1, scale * b.r1 * b.ratio],
            across: of(&|i| damp - 1.0 / solutes[i].t2_s - pools[i].rate),
            along: of(&|i| damp - pools[i].r1 - pools[i].rate),
            turns: of(&shift),
            to: of(&|i| pools[i].ratio * pools[i].rate),
            from: of(&|i| pools[i].rate),
            sources: of(&|i| pools[i].r1 * pools[i].ratio),
            absorbs,
            field,
            coefficients,
            orders,
            parts: parts as usize,
            frame: [cos, sin],
        }
    }

    /// `p += 2 M u` under the field `w` (scaled) with the decay `bound` of the bound pool.
    #[inline(always)]
    fn add(&self, w: f64, bound: f64, u: &Full, p: &mut Full) {
        let [wx, wy, wz] = u.water;
        let ([ux, uy, uz], [px, py, pz]) = (&u.lines, &mut p.lines);
        let mut into = [[0.0; 4]; 3];
        for first in (0..self.wide).step_by(4) {
            for q in 0..4 {
                let i = first + q;
                let (x, y, z, to, from) = (ux[i], uy[i], uz[i], self.to[i], self.from[i]);
                px[i] += self.across[i] * x - self.turns[i] * y + to * wx;
                py[i] += self.across[i] * y + self.turns[i] * x - w * z + to * wy;
                pz[i] += self.along[i] * z + w * y + to * wz + self.sources[i] * u.one;
                into[0][q] += from * x;
                into[1][q] += from * y;
                into[2][q] += from * z;
            }
        }
        let [ix, iy, iz] = into.map(|v| v[0] + v[1] + v[2] + v[3]);
        p.water[0] += self.water[0] * wx - self.turn * wy + ix;
        p.water[1] += self.water[0] * wy + self.turn * wx - w * wz + iy;
        p.water[2] +=
            self.water[1] * wz + w * wy + iz + self.from_bound * u.bound + self.source[0] * u.one;
        p.bound += bound * u.bound + self.to_bound * wz + self.source[1] * u.one;
        p.one += self.one * u.one;
    }

    /// `u` after one step of relative amplitude `v`.
    #[inline(always)]
    fn step(&self, v: f64, u: &mut Full) {
        let w1 = self.field * v;
        let (w, bound) = (
            self.scale * w1,
            self.bound - self.scale * self.absorbs * w1 * w1,
        );
        for _ in 0..self.parts {
            let mut old = *u;
            let mut now = Full::zero();
            self.add(w, bound, u, &mut now);
            now.each(self.wide, u, |n, _| *n *= 0.5);
            let c = &self.coefficients;
            u.each(self.wide, &now, |s, n| *s = c[0] * *s + c[1] * n);
            for c in &c[2..self.orders] {
                self.add(w, bound, &now, &mut old);
                std::mem::swap(&mut now, &mut old);
                u.each(self.wide, &now, |s, n| *s += c * n);
            }
        }
    }
}

impl Full {
    pub fn zero() -> Full {
        Full {
            water: [0.0; 3],
            bound: 0.0,
            one: 0.0,
            lines: [[0.0; MAX_SOLUTES]; 3],
        }
    }

    #[inline(always)]
    fn each(&mut self, wide: usize, o: &Full, f: impl Fn(&mut f64, f64)) {
        for d in 0..3 {
            f(&mut self.water[d], o.water[d]);
            for (a, b) in self.lines[d][..wide].iter_mut().zip(&o.lines[d][..wide]) {
                f(a, *b);
            }
        }
        f(&mut self.bound, o.bound);
        f(&mut self.one, o.one);
    }

    pub fn state(&self, solutes: usize) -> State {
        let mut v = [0.0; MAX_N];
        v[0] = self.water[2];
        v[1..=solutes].copy_from_slice(&self.lines[2][..solutes]);
        (v[solutes + 1], v[solutes + 2]) = (self.bound, self.one);
        v
    }

    pub fn along(&mut self, v: &State, solutes: usize) {
        self.water[2] = v[0];
        self.lines[2][..solutes].copy_from_slice(&v[1..=solutes]);
        (self.bound, self.one) = (v[solutes + 1], v[solutes + 2]);
    }
}

/// `u` after one pulse of the relative amplitudes `steps`.
#[multiversion(targets("x86_64+avx2+fma"))]
pub fn pulse(series: &Series, steps: &[f64], u: &mut Full) {
    steps.iter().for_each(|v| series.step(*v, u));
}
