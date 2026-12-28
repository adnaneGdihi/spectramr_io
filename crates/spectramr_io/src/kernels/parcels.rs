//! Parcels of blood that come into an excited slice, stay and leave: the magnetisation of each, pulse
//! by pulse, and its sum over the slice. The volume below a parcel never changes, so a table of
//! heights over volume and contraction moves them all. `backend/cuda/parcels.cu` is its twin.

use crate::core::error::{Error, Result};
use crate::core::scoped_par;

/// The most parcels of one scan: `PA_OWN` of the kernel for each of its threads.
pub const PARCELS: usize = 64 * 256;
/// The most groups of parcels, ventricles.
pub const GROUPS: usize = 4;

/// What moves the parcels; the arrays are those of the kernel.
#[derive(Clone, Copy)]
pub struct Scan<'a> {
    /// `(kind, 3 + 4 bins)`: what longitudinal and transverse (re, im) magnetisation keep over a repetition; then per
    /// bin of the slice the cosine and sine of its flip and the signal (re, im) of blood at rest.
    pub kinds: &'a [f64],
    /// `(level, edge)`: the height of each edge, a parcel more than the parcels of every group.
    pub table: &'a [f32],
    /// `(pulse, 3 + group)`: the level, how much higher the heart is, the volume a group holds, and last the turns
    /// that the phase of the pulse gains on the one before.
    pub train: &'a [f32],
    /// `(group, 3)`: its parcels, the volume below the first and that of one.
    pub groups: &'a [f32],
    /// Of every pulse, its row in the result or -1.
    pub due: &'a [i32],
    pub levels: usize,
    pub bins: usize,
    pub wanted: usize,
    /// Whether the train is one lap of an endless one; else all blood starts at equilibrium.
    pub periodic: bool,
    /// The lower end of the slice and the thickness of a bin.
    pub low: f32,
    pub width: f32,
    /// Turns per unit of height at the pulse before and at this one, that the gradients in between leave.
    pub spoil: [f32; 2],
}

impl Scan<'_> {
    pub fn ngroup(&self) -> usize {
        self.groups.len() / 3
    }

    pub fn parcels(&self) -> usize {
        self.groups
            .as_chunks::<3>()
            .0
            .iter()
            .map(|g| g[0] as usize)
            .sum()
    }

    pub fn edges(&self) -> usize {
        self.parcels() + self.ngroup()
    }

    pub fn nkind(&self) -> usize {
        self.kinds.len() / (3 + 4 * self.bins)
    }

    /// Whether the pulses' phases or the gradients turn a parcel, beside what its kind does.
    pub fn turns(&self) -> bool {
        let last = 2 + self.ngroup();
        self.spoil != [0.0; 2] || self.train.chunks_exact(last + 1).any(|p| p[last] != 0.0)
    }

    /// Values of the result `(kind, wanted, group, 4)`: the signal of the parcels and that of blood at rest (re, im
    /// each), summed over the slice by length.
    pub fn size(&self) -> usize {
        self.nkind() * self.wanted * self.ngroup() * 4
    }

    pub fn check(&self) -> Result<()> {
        let bad = |what: &str| Err(Error::Value(format!("parcels: {what}")));
        let pulses = self.due.len();
        if !(1..=GROUPS).contains(&self.ngroup()) || !self.groups.len().is_multiple_of(3) {
            return bad("needs one to four groups of three values");
        }
        if self
            .groups
            .as_chunks::<3>()
            .0
            .iter()
            .any(|g| !(g[0] >= 1.0 && g[0] <= PARCELS as f32))
        {
            return bad("every group needs parcels");
        }
        if self.parcels() > PARCELS {
            return bad(&format!(
                "{} exceed the {PARCELS} of one scan",
                self.parcels()
            ));
        }
        if self.levels < 2 || self.table.len() != self.levels * self.edges() {
            return bad("the table must hold (level, edge) heights of two levels or more");
        }
        if self.bins == 0
            || self.kinds.is_empty()
            || !self.kinds.len().is_multiple_of(3 + 4 * self.bins)
        {
            return bad("kinds must hold (kind, 3 + 4 bins) values");
        }
        if self.train.len() != pulses * (3 + self.ngroup()) {
            return bad("the train must hold (pulse, 3 + group) values");
        }
        let top = (self.levels - 1) as f32;
        if self
            .train
            .chunks_exact(3 + self.ngroup())
            .any(|p| !(p[0] >= 0.0 && p[0] <= top))
        {
            return bad("a level lies outside the table");
        }
        if self.spoil.iter().any(|v| !v.is_finite()) || self.train.iter().any(|v| !v.is_finite()) {
            return bad("the turns must be finite");
        }
        if self.periodic && self.turns() {
            return bad("a lap of a train whose pulses change their phase does not repeat");
        }
        if self
            .due
            .iter()
            .any(|&d| d >= 0 && d as usize >= self.wanted)
        {
            return bad("a pulse is due beyond the result");
        }
        if !(self.width > 0.0 && self.low.is_finite()) {
            return bad("the bins need a thickness");
        }
        Ok(())
    }
}

struct Parcel {
    group: usize,
    edge: usize,
    middle: f32,
}

fn parcels(s: &Scan) -> Vec<Parcel> {
    let mut out = Vec::with_capacity(s.parcels());
    for (group, g) in s.groups.as_chunks::<3>().0.iter().enumerate() {
        for i in 0..g[0] as usize {
            let middle = g[1] + (i as f32 + 0.5) * g[2];
            out.push(Parcel {
                group,
                edge: out.len() + group,
                middle,
            });
        }
    }
    out
}

/// Where a parcel is at a pulse: its bin or -1, whether the ventricle has no room for it, its length in the slice and
/// its height.
type Place = (i32, bool, f32, f32);

fn place(s: &Scan, own: &[Parcel], pulse: usize, to: &mut [Place]) {
    let now = &s.train[pulse * (3 + s.ngroup())..][..3 + s.ngroup()];
    let row = (now[0] as usize).min(s.levels - 2);
    let (on, edges) = (now[0] - row as f32, s.edges());
    let (a, b) = s.table[row * edges..][..2 * edges].split_at(edges);
    let high = s.low + s.width * s.bins as f32;
    for (p, to) in own.iter().zip(to) {
        let at = |e: usize| a[e] + (b[e] - a[e]) * on + now[1];
        let (below, above) = (at(p.edge), at(p.edge + 1));
        let gone = p.middle > now[2 + p.group];
        let height = 0.5 * (below + above);
        let bin = (height - s.low) / s.width;
        *to = if gone || !(bin >= 0.0 && bin < s.bins as f32) {
            (-1, gone, 0.0, height)
        } else {
            let length = above.min(high) - below.max(s.low);
            (bin as i32, false, length, height)
        };
    }
}

macro_rules! step {
    ($name:ident, $t:ty) => {
        /// One repetition of an equilibrium `whole`, then the pulse.
        fn $name(m: &mut [$t; 3], kind: &[f64], bin: i32, gone: bool, whole: $t) {
            if gone {
                *m = [0.0, 0.0, whole];
                return;
            }
            let (e1, re, im) = (kind[0] as $t, kind[1] as $t, kind[2] as $t);
            let (x, y) = (m[0] * re - m[1] * im, m[0] * im + m[1] * re);
            let z = m[2] * e1 + whole * (1.0 - kind[0]) as $t;
            *m = if bin >= 0 {
                let at = 3 + 4 * bin as usize;
                let (c, s) = (kind[at] as $t, kind[at + 1] as $t);
                [c * x + s * z, y, c * z - s * x]
            } else {
                [x, y, z]
            };
        }
    };
}
step!(step32, f32);
step!(step64, f64);

/// The transverse part of `m` turned by `-turns`, as a pulse whose phase has grown by them sees it.
fn turn(m: &mut [f32; 3], turns: f32) {
    let (s, c) = (-std::f32::consts::TAU * (turns - turns.round())).sin_cos();
    (m[0], m[1]) = (m[0] * c - m[1] * s, m[0] * s + m[1] * c);
}

/// What a lap that made `lap` of the unit vectors and `own` of nothing repeats for ever. `I - lap` is
/// far from singular on its diagonal: a lap shrinks every vector.
fn fixed(lap: &[[f64; 3]; 3], own: [f64; 3]) -> [f64; 3] {
    let mut a = [[0.0; 4]; 3];
    for (i, row) in a.iter_mut().enumerate() {
        for j in 0..3 {
            row[j] = f64::from(u8::from(i == j)) - lap[j][i];
        }
        row[3] = own[i];
    }
    for c in 0..3 {
        let pivot = a[c];
        for (r, row) in a.iter_mut().enumerate() {
            if r != c {
                let f = row[c] / pivot[c];
                for j in c..4 {
                    row[j] -= f * pivot[j];
                }
            }
        }
    }
    [a[0][3] / a[0][0], a[1][3] / a[1][1], a[2][3] / a[2][2]]
}

/// The result of [`Scan::size`] values, each kind on one of `threads` threads.
pub fn follow(s: &Scan, threads: usize) -> Result<Vec<f32>> {
    s.check()?;
    let mut out = vec![0f32; s.size()];
    if out.is_empty() {
        return Ok(out);
    }
    let own = parcels(s);
    let turns = s.turns();
    let (each, width) = (s.wanted * s.ngroup() * 4, 3 + 4 * s.bins);
    scoped_par::try_for_each_run(&mut out, each, threads, |first, run| {
        let mut at = vec![(-1, false, 0f32, 0f32); own.len()];
        let mut before = Vec::new();
        for (k, out) in run.chunks_exact_mut(each).enumerate() {
            let kind = &s.kinds[(first + k) * width..][..width];
            let mut m = vec![[0f32, 0.0, 1.0]; own.len()];
            if s.periodic {
                let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]];
                let mut laps = vec![unit; own.len()];
                for q in 0..s.due.len() {
                    place(s, &own, q, &mut at);
                    for (lap, &(bin, gone, ..)) in laps.iter_mut().zip(&at) {
                        for (j, v) in lap.iter_mut().enumerate() {
                            step64(v, kind, bin, gone, f64::from(u8::from(j == 3)));
                        }
                    }
                }
                for (m, lap) in m.iter_mut().zip(&laps) {
                    *m = fixed(&[lap[0], lap[1], lap[2]], lap[3]).map(|v| v as f32);
                }
            }
            for (q, &due) in s.due.iter().enumerate() {
                if turns {
                    before.clone_from(&at);
                }
                place(s, &own, q, &mut at);
                if turns && q > 0 {
                    let grown = s.train[q * (3 + s.ngroup()) + 2 + s.ngroup()];
                    for ((m, now), last) in m.iter_mut().zip(&at).zip(&before) {
                        turn(m, grown + s.spoil[0] * last.3 + s.spoil[1] * now.3);
                    }
                }
                let mut sum = [[0f64; 4]; GROUPS];
                for ((m, &(bin, gone, length, _)), p) in m.iter_mut().zip(&at).zip(&own) {
                    step32(m, kind, bin, gone, 1.0);
                    if due >= 0 && bin >= 0 {
                        let rest = &kind[5 + 4 * bin as usize..][..2];
                        let seen = [m[0], m[1], rest[0] as f32, rest[1] as f32];
                        for (to, v) in sum[p.group].iter_mut().zip(seen) {
                            *to += f64::from(length * v);
                        }
                    }
                }
                if due >= 0 {
                    let to = &mut out[due as usize * s.ngroup() * 4..][..s.ngroup() * 4];
                    for (to, v) in to.iter_mut().zip(sum.as_flattened()) {
                        *to = *v as f32;
                    }
                }
            }
        }
        Ok::<(), Error>(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan<'a>(kinds: &'a [f64], groups: &'a [f32], train: &'a [f32], due: &'a [i32]) -> Scan<'a> {
        Scan {
            kinds,
            table: &[-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
            train,
            groups,
            due,
            levels: 2,
            bins: 1,
            wanted: 1,
            periodic: false,
            low: -1.0,
            width: 2.0,
            spoil: [0.0; 2],
        }
    }

    #[test]
    fn fresh_blood_gives_the_sine_and_rest_is_what_was_given() {
        // Two parcels of which the second has no room: only the first counts.
        let kind = [0.9, 0.0, 0.0, 0.6, 0.8, 0.25, -0.5];
        let s = scan(&kind, &[2.0, 0.0, 1.0], &[0.0, 0.0, 1.0, 0.0], &[0]);
        let out = follow(&s, 1).unwrap();
        for (got, want) in out.iter().zip([0.8, 0.0, 0.25, -0.5]) {
            assert!((got - want).abs() < 1e-6, "{out:?}");
        }
    }

    #[test]
    fn a_pulse_sees_what_is_left_turned_by_its_phase_and_by_the_gradient() {
        // A 90 degree pulse, then one of 0 degrees after a quarter turn of its phase and one of the gradient
        // at the height 0.5: the first parcel alone counts, and half a turn takes x to -x.
        let kind = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let train = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.375];
        let mut s = scan(&kind, &[2.0, 0.0, 1.0], &train, &[0, -1]);
        assert!((follow(&s, 1).unwrap()[0] - 1.0).abs() < 1e-6);
        let mut m = [1.0, 0.0, 0.0];
        turn(&mut m, 0.25);
        assert!((m[1] + 1.0).abs() < 1e-6 && m[0].abs() < 1e-6, "{m:?}");
        // The heights are -0.5 and 0.5 before and after: their mean is 0 and only the phase turns.
        s.due = &[-1, 0];
        s.spoil = [3.5; 2];
        let out = follow(&s, 1).unwrap();
        let y = -(std::f32::consts::TAU * 0.375).sin();
        assert!((out[1] - y).abs() < 1e-5, "{out:?}");
        // The height before counts by the first number and the height now by the second: a quarter turn less.
        s.spoil = [3.75, 3.25];
        let out = follow(&s, 1).unwrap();
        let y = -(std::f32::consts::TAU * 0.125).sin();
        assert!((out[1] - y).abs() < 1e-5, "{out:?}");
    }

    #[test]
    fn arrays_that_do_not_fit_are_refused() {
        let kind = [0.9, 0.0, 0.0, 0.6, 0.8, 0.25, -0.5];
        let good = scan(&kind, &[2.0, 0.0, 1.0], &[0.0, 0.0, 1.0, 0.0], &[0]);
        assert!(good.check().is_ok());
        let bad = [
            Scan {
                groups: &[0.0, 0.0, 1.0],
                ..good
            },
            Scan {
                groups: &[3.0, 0.0, 1.0],
                ..good
            },
            Scan {
                groups: &[1e6, 0.0, 1.0],
                ..good
            },
            Scan {
                kinds: &kind[..5],
                ..good
            },
            Scan {
                train: &[2.0, 0.0, 1.0, 0.0],
                ..good
            },
            Scan {
                train: &[f32::NAN, 0.0, 1.0, 0.0],
                ..good
            },
            Scan {
                train: &[0.0, 0.0],
                ..good
            },
            Scan { due: &[1], ..good },
            Scan { width: 0.0, ..good },
            Scan { levels: 1, ..good },
            Scan {
                spoil: [0.0, f32::NAN],
                ..good
            },
            Scan {
                spoil: [1.0; 2],
                periodic: true,
                ..good
            },
        ];
        for (i, s) in bad.iter().enumerate() {
            assert!(s.check().is_err(), "case {i}");
        }
    }
}
