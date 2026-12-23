//! The unscaled DFT of as many lines as a register has lanes, in place: value `k` of every line sits
//! side by side, so no butterfly shuffles a register and any width runs in full.
//!
//! [`Lanes::forward`] is decimation in frequency and leaves its output in [`Lanes::order`];
//! [`Lanes::back`], its conjugate transpose stage by stage, takes that order and returns to the
//! natural one. A filter between the two keeps its weights in that order, so nothing reorders.
//! A lane's arithmetic does not depend on what the others hold.

use super::FftReal;
use crate::kernels::simd::{Job, Line, Vf, floats, lanes, run};
use num_complex::Complex;
use rustfft::{Fft, FftDirection};
use std::sync::Arc;

/// A complex register.
#[derive(Clone, Copy)]
pub struct Cx<V>(pub V, pub V);

impl<V: Vf> Cx<V> {
    /// # Safety
    /// `p` is valid for `2 L` reads.
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> Self {
        // SAFETY: the caller's.
        unsafe { Cx(V::load(p), V::load(p.add(V::L))) }
    }
    /// # Safety
    /// `p` is valid for `2 L` writes.
    #[inline(always)]
    pub unsafe fn store(self, p: *mut f32) {
        // SAFETY: the caller's.
        unsafe {
            self.0.store(p);
            self.1.store(p.add(V::L));
        }
    }
    /// The parts of `2 L` floats that alternate them, and back.
    #[inline(always)]
    pub fn parts(self) -> Self {
        let (re, im) = self.0.unzip(self.1);
        Cx(re, im)
    }
    #[inline(always)]
    pub fn pairs(self) -> Self {
        let (a, b) = self.0.zip(self.1);
        Cx(a, b)
    }
    #[inline(always)]
    pub fn plus(self, b: Self) -> Self {
        Cx(self.0.add(b.0), self.1.add(b.1))
    }
    #[inline(always)]
    fn minus(self, b: Self) -> Self {
        Cx(self.0.sub(b.0), self.1.sub(b.1))
    }
    #[inline(always)]
    pub fn times(self, b: Self) -> Self {
        Cx(
            self.0.msub(b.0, self.1.mul(b.1)),
            self.0.madd(b.1, self.1.mul(b.0)),
        )
    }
    /// `self g + c` for a real `g`.
    #[inline(always)]
    fn madd(self, g: V, c: Self) -> Self {
        Cx(self.0.madd(g, c.0), self.1.madd(g, c.1))
    }
    /// `self - i b` and `self + i b`.
    #[inline(always)]
    fn split(self, b: Self) -> (Self, Self) {
        (
            Cx(self.0.add(b.1), self.1.sub(b.0)),
            Cx(self.0.sub(b.1), self.1.add(b.0)),
        )
    }
    #[inline(always)]
    fn swap(self) -> Self {
        Cx(self.1, self.0)
    }
}

struct Stage {
    r: usize,
    /// Length of the DFTs left after it.
    m: usize,
    /// `exp(-2 pi i q j / (r m))`, for each `j` those of `q = 1 .. r`.
    twiddles: Vec<[f32; 2]>,
}

/// The plan of one length.
pub struct Lanes {
    n: usize,
    stages: Vec<Stage>,
    /// rustfft's plans, for a length with a prime factor above 5.
    other: Option<[Arc<dyn Fft<f32>>; 2]>,
    order: Vec<usize>,
}

/// Radices of `n`, or `None`. As few stages as radix 8 allows without one of radix 2.
fn radices(n: usize) -> Option<Vec<usize>> {
    let (mut twos, mut left, mut out) = (n.trailing_zeros(), n >> n.trailing_zeros(), vec![]);
    while twos > 0 {
        let by = match twos {
            1 => 1,
            2 | 4 => 2,
            _ => 3,
        };
        out.push(1 << by);
        twos -= by;
    }
    for r in [3, 5] {
        while left.is_multiple_of(r) {
            out.push(r);
            left /= r;
        }
    }
    (left == 1).then_some(out)
}

impl Lanes {
    /// `n > 0`.
    pub fn new(n: usize) -> Self {
        let Some(radices) = radices(n) else {
            return Lanes {
                n,
                stages: vec![],
                other: Some(
                    [FftDirection::Forward, FftDirection::Inverse].map(|d| f32::plan(n, d)),
                ),
                order: (0..n).collect(),
            };
        };
        let (mut left, mut stages, mut order) = (n, vec![], vec![0]);
        for r in radices {
            let m = left / r;
            let turn = |e: usize| {
                let (s, c) = (-std::f64::consts::TAU * e as f64 / left as f64).sin_cos();
                [c as f32, s as f32]
            };
            let twiddles = (0..m).flat_map(|j| (1..r).map(move |q| turn(q * j)));
            stages.push(Stage {
                r,
                m,
                twiddles: twiddles.collect(),
            });
            left = m;
        }
        // Position `q m + p` of a stage's block holds the frequency `q + r k`, `k` that of `p`.
        for s in stages.iter().rev() {
            let block = |q| order.iter().map(move |k| q + s.r * k);
            order = (0..s.r).flat_map(block).collect();
        }
        Lanes {
            n,
            stages,
            other: None,
            order,
        }
    }

    /// Cache lines [`Lanes::forward`] and [`Lanes::back`] take: value `k` of every line is `2 L`
    /// floats from `2 L k`, the real parts first, with `L = simd::lanes()`.
    pub fn lines(&self) -> usize {
        self.n * lanes() / 8
    }

    /// The frequency at each position of [`Lanes::forward`]'s output.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// `x[p] = sum_j exp(-2 pi i j k / n) x[j]`, `k = order[p]`.
    pub fn forward(&self, x: &mut [Line]) {
        self.pass::<false>(x);
    }

    /// `x[j] = sum_p exp(2 pi i j k / n) x[p]`, `k = order[p]`.
    pub fn back(&self, x: &mut [Line]) {
        self.pass::<true>(x);
    }

    fn pass<const BACK: bool>(&self, x: &mut [Line]) {
        assert_eq!(x.len(), self.lines());
        match &self.other {
            None => run(Pass::<BACK>(&self.stages, x)),
            Some(plans) => one_by_one(&*plans[usize::from(BACK)], x),
        }
    }
}

fn one_by_one(plan: &dyn Fft<f32>, x: &mut [Line]) {
    let l = lanes();
    let x = floats(x);
    let mut line = vec![Complex::default(); x.len() / (2 * l)];
    let mut scratch = vec![Complex::default(); plan.get_inplace_scratch_len()];
    for k in 0..l {
        for (z, v) in line.iter_mut().zip(x.chunks(2 * l)) {
            *z = Complex::new(v[k], v[l + k]);
        }
        plan.process_with_scratch(&mut line, &mut scratch);
        for (z, v) in line.iter().zip(x.chunks_mut(2 * l)) {
            (v[k], v[l + k]) = (z.re, z.im);
        }
    }
}

struct Pass<'a, const BACK: bool>(&'a [Stage], &'a mut [Line]);

impl<const BACK: bool> Job for Pass<'_, BACK> {
    #[inline(always)]
    fn run<V: Vf>(self) {
        let Pass(stages, x) = self;
        for i in 0..stages.len() {
            let s = &stages[if BACK { stages.len() - 1 - i } else { i }];
            match s.r {
                2 => stage::<V, 2, BACK>(x, s),
                3 => stage::<V, 3, BACK>(x, s),
                4 => stage::<V, 4, BACK>(x, s),
                5 => stage::<V, 5, BACK>(x, s),
                _ => stage::<V, 8, BACK>(x, s),
            }
        }
    }
}

/// Butterflies then twiddles; the way back is the conjugate transpose, twiddles first, and runs the
/// forward arithmetic between two exchanges of the parts, which are two conjugations.
#[inline(always)]
fn stage<V: Vf, const R: usize, const BACK: bool>(x: &mut [Line], s: &Stage) {
    let (m, z) = (s.m, 2 * V::L);
    let block = R * m * z;
    let blocks = size_of_val(x) / size_of::<f32>() / block;
    assert_eq!(s.twiddles.len(), m * (R - 1));
    let x = x.as_mut_ptr().cast::<f32>();
    for b in 0..blocks {
        for j in 0..m {
            let mut a = [Cx(V::splat(0.0), V::splat(0.0)); R];
            // SAFETY: `b block + (q m + j) z + z <= blocks block`, inside `x`; `j (R - 1) + q - 1`
            // is below the length asserted above.
            unsafe {
                let at = x.add(b * block + j * z);
                let w = s.twiddles.as_ptr().add(j * (R - 1));
                for (q, a) in a.iter_mut().enumerate() {
                    *a = Cx::load(at.add(q * m * z));
                    if BACK {
                        *a = turned(a.swap(), w, q, m);
                    }
                }
                dft(&mut a);
                for (q, a) in a.into_iter().enumerate() {
                    let y = if BACK { a.swap() } else { turned(a, w, q, m) };
                    y.store(at.add(q * m * z));
                }
            }
        }
    }
}

/// `a` times the twiddle of `q` in `w`; the last stage's and the first of each are 1.
///
/// # Safety
/// `w` is valid for `q` reads.
#[inline(always)]
unsafe fn turned<V: Vf>(a: Cx<V>, w: *const [f32; 2], q: usize, m: usize) -> Cx<V> {
    if m == 1 || q == 0 {
        return a;
    }
    // SAFETY: the caller's.
    let [c, s] = unsafe { *w.add(q - 1) };
    a.times(Cx(V::splat(c), V::splat(s)))
}

#[inline(always)]
fn four<V: Vf>([a, b, c, d]: [Cx<V>; 4]) -> [Cx<V>; 4] {
    let (p, m, q, n) = (a.plus(c), a.minus(c), b.plus(d), b.minus(d));
    let (one, three) = m.split(n);
    [p.plus(q), one, p.minus(q), three]
}

/// The `R`-point DFT, of any radix [`radices`] gives.
#[inline(always)]
fn dft<V: Vf, const R: usize>(a: &mut [Cx<V>; R]) {
    match R {
        2 => (a[0], a[1]) = (a[0].plus(a[1]), a[0].minus(a[1])),
        3 => {
            let (p, m) = (a[1].plus(a[2]), a[1].minus(a[2]));
            let s = V::splat(0.866_025_4);
            let c = p.madd(V::splat(-0.5), a[0]);
            a[0] = a[0].plus(p);
            (a[1], a[2]) = c.split(Cx(m.0.mul(s), m.1.mul(s)));
        }
        4 => [a[0], a[1], a[2], a[3]] = four([a[0], a[1], a[2], a[3]]),
        5 => {
            let (p, m) = (a[1].plus(a[4]), a[1].minus(a[4]));
            let (q, n) = (a[2].plus(a[3]), a[2].minus(a[3]));
            let (c1, c2) = (V::splat(0.309_017), V::splat(-0.809_017));
            let (s1, s2) = (V::splat(0.951_056_5), V::splat(0.587_785_25));
            let c = q.madd(c2, p.madd(c1, a[0]));
            let d = q.madd(c1, p.madd(c2, a[0]));
            let s = Cx(m.0.madd(s1, n.0.mul(s2)), m.1.madd(s1, n.1.mul(s2)));
            let t = Cx(m.0.msub(s2, n.0.mul(s1)), m.1.msub(s2, n.1.mul(s1)));
            a[0] = a[0].plus(p).plus(q);
            (a[1], a[4]) = c.split(s);
            (a[2], a[3]) = d.split(t);
        }
        _ => {
            let e = four([a[0], a[2], a[4], a[6]]);
            let o = four([a[1], a[3], a[5], a[7]]);
            let h = V::splat(std::f32::consts::FRAC_1_SQRT_2);
            // (1 - i) o1 and (-1 - i) o3, still to be scaled by h.
            let u = Cx(o[1].0.add(o[1].1), o[1].1.sub(o[1].0));
            let v = Cx(o[3].1.sub(o[3].0), o[3].0.add(o[3].1));
            (a[0], a[4]) = (e[0].plus(o[0]), e[0].minus(o[0]));
            (a[2], a[6]) = e[2].split(o[2]);
            a[1] = u.madd(h, e[1]);
            a[5] = Cx(u.0.nmadd(h, e[1].0), u.1.nmadd(h, e[1].1));
            a[3] = Cx(v.0.madd(h, e[3].0), v.1.nmadd(h, e[3].1));
            a[7] = Cx(v.0.nmadd(h, e[3].0), v.1.madd(h, e[3].1));
        }
    }
}

#[cfg(test)]
#[path = "tests_lanes.rs"]
mod tests;
