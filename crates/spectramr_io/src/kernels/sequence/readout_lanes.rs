//! The time courses of [`LANES`] cells side by side and their sum over the cells into every coil.

use super::{C32, C64};
use crate::kernels::simd::{Job, Vf, run};
use multiversion::multiversion;
use std::ops::Range;

pub(super) const LANES: usize = 16;
type Lanes<T> = [T; LANES];

/// Complex numbers with the real and the imaginary parts apart.
pub(super) struct Split {
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Split {
    pub fn zeros(n: usize) -> Self {
        let (re, im) = (vec![0.0; n], vec![0.0; n]);
        Split { re, im }
    }

    pub fn clear(&mut self) {
        self.re.fill(0.0);
        self.im.fill(0.0);
    }

    pub fn set(&mut self, i: usize, v: C32) {
        (self.re[i], self.im[i]) = (v.re, v.im);
    }

    pub fn at(&self, i: usize) -> C32 {
        C32::new(self.re[i], self.im[i])
    }
}

/// How a cell goes on from one sample to the next.
#[derive(Clone, Copy, Debug)]
pub(super) enum Turn {
    Before,
    After,
    /// The echo falls between the two; the time that T2' still acts for, in seconds.
    Between(f64),
}

/// What [`course`] makes of a few cells: the samples `(sample, lane)`.
pub(super) struct Course {
    re: Vec<Lanes<f32>>,
    im: Vec<Lanes<f32>>,
    /// Where the phases along x of each lane begin.
    pub x: Lanes<usize>,
    z: [Lanes<f64>; 2],
    /// `[before, after][re, im]`.
    step: [[Lanes<f64>; 2]; 2],
    r2_prime: Lanes<f64>,
}

impl Course {
    pub fn new(samples: usize) -> Self {
        Course {
            re: vec![[0.0; LANES]; samples],
            im: vec![[0.0; LANES]; samples],
            x: [0; LANES],
            z: [[0.0; LANES]; 2],
            step: [[[0.0; LANES]; 2]; 2],
            r2_prime: [0.0; LANES],
        }
    }

    /// Without a cell in any lane.
    pub fn reset(&mut self) {
        self.x = [0; LANES];
        self.z = [[0.0; LANES]; 2];
        self.step = [[[0.0; LANES]; 2]; 2];
        self.r2_prime = [0.0; LANES];
    }

    /// Lane `l` starts a segment at `z` and goes on by `step`.
    pub fn set(&mut self, l: usize, z: C64, step: [C64; 2], r2_prime: f64) {
        (self.z[0][l], self.z[1][l]) = (z.re, z.im);
        for (to, s) in self.step.iter_mut().zip(step) {
            (to[0][l], to[1][l]) = (s.re, s.im);
        }
        self.r2_prime[l] = r2_prime;
    }

    pub fn scale(&mut self, m: usize, l: usize, by: f32) {
        self.re[m][l] *= by;
        self.im[m][l] *= by;
    }
}

/// Lanes whose state and steps fit into the registers of AVX2.
const HALF: usize = LANES / 2;

/// The samples `range` of every lane.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
pub(super) fn course(c: &mut Course, turns: &[Turn], range: Range<usize>) {
    let turns = &turns[range.clone()];
    let part = |v: &Lanes<f64>, h: usize| -> [f64; HALF] { v.as_chunks().0[h] };
    for h in 0..LANES / HALF {
        let (mut zr, mut zi) = (part(&c.z[0], h), part(&c.z[1], h));
        let step = c.step.each_ref().map(|s| s.each_ref().map(|v| part(v, h)));
        let r2_prime = part(&c.r2_prime, h);
        let samples = c.re[range.clone()].iter_mut().zip(&mut c.im[range.clone()]);
        for ((re, im), turn) in samples.zip(turns) {
            let (re, im) = (
                &mut re.as_chunks_mut::<HALF>().0[h],
                &mut im.as_chunks_mut::<HALF>().0[h],
            );
            for l in 0..HALF {
                (re[l], im[l]) = (zr[l] as f32, zi[l] as f32);
            }
            let between;
            let [sr, si] = match *turn {
                Turn::Before => &step[0],
                Turn::After => &step[1],
                Turn::Between(left) => {
                    let by = r2_prime.map(|r| (left * r).exp());
                    between = step[1].map(|s| std::array::from_fn(|l| s[l] * by[l]));
                    &between
                }
            };
            for l in 0..HALF {
                let (r, i) = (zr[l], zi[l]);
                zr[l] = r * sr[l] - i * si[l];
                zi[l] = r * si[l] + i * sr[l];
            }
        }
    }
}

/// What [`gather`] adds: each course of `course` times its phases along x, times `off` where there is
/// one, times the sensitivity `[re, im]` of its cell, to `row` `(coil, sample)`, lane after lane.
struct Gather<'a> {
    course: &'a Course,
    cells: usize,
    x_phase: &'a Split,
    off: Option<&'a Split>,
    coils: &'a [[Lanes<f32>; 2]],
    row: &'a mut Split,
}

/// `a b` of complex numbers, never fused: a sum has the bits of the scalar one.
#[inline(always)]
fn times<V: Vf>([a, b]: [V; 2], [c, d]: [V; 2]) -> [V; 2] {
    [a.mul(c).sub(b.mul(d)), a.mul(d).add(b.mul(c))]
}

impl Job for Gather<'_> {
    #[inline(always)]
    fn run<V: Vf>(self) {
        let samples = self.course.re.len();
        let sized = |s: &Split, n: usize| s.re.len() >= n && s.im.len() >= n;
        assert!(samples.is_multiple_of(LANES) && self.course.im.len() == samples);
        assert!(
            self.course
                .x
                .iter()
                .all(|x| sized(self.x_phase, x + samples))
        );
        assert!(self.off.is_none_or(|o| sized(o, LANES * samples)));
        assert!(sized(self.row, self.coils.len() * samples));
        // SAFETY: `at` is below `samples`, a multiple of every `L`, and the asserts above give each
        // buffer the elements that are read or written from there; `L` divides `LANES`.
        let pair = |s: &Split, at: usize| unsafe {
            [
                V::load(s.re.as_ptr().add(at)),
                V::load(s.im.as_ptr().add(at)),
            ]
        };
        for at in (0..samples).step_by(V::L) {
            for first in (0..self.cells).step_by(V::L) {
                let [mut re, mut im] = [[V::splat(0.0); LANES]; 2];
                // SAFETY: as above.
                unsafe {
                    for m in 0..V::L {
                        re[m] = V::load(self.course.re[at + m].as_ptr().add(first));
                        im[m] = V::load(self.course.im[at + m].as_ptr().add(first));
                    }
                    V::transpose(re.as_mut_ptr());
                    V::transpose(im.as_mut_ptr());
                }
                for l in 0..V::L {
                    let mut v = times(
                        [re[l], im[l]],
                        pair(self.x_phase, self.course.x[first + l] + at),
                    );
                    if let Some(off) = self.off {
                        v = times(v, pair(off, (first + l) * samples + at));
                    }
                    [re[l], im[l]] = v;
                }
                for (coil, [cr, ci]) in self.coils.iter().enumerate() {
                    let to = coil * samples + at;
                    let [mut r, mut i] = pair(self.row, to);
                    for l in 0..V::L {
                        let by = [V::splat(cr[first + l]), V::splat(ci[first + l])];
                        let [a, b] = times(by, [re[l], im[l]]);
                        (r, i) = (r.add(a), i.add(b));
                    }
                    // SAFETY: as above.
                    unsafe {
                        r.store(self.row.re.as_mut_ptr().add(to));
                        i.store(self.row.im.as_mut_ptr().add(to));
                    }
                }
            }
        }
    }
}

/// Adds the first `cells` lanes to `row` `(coil, sample)`, one after another.
pub(super) fn gather(
    course: &Course,
    cells: usize,
    x_phase: &Split,
    off: Option<&Split>,
    coils: &[[Lanes<f32>; 2]],
    row: &mut Split,
) {
    run(Gather {
        course,
        cells,
        x_phase,
        off,
        coils,
        row,
    });
}
