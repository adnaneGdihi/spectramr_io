//! One tile of the fused normal operator (`space_cpu_gram.rs`): as many lines as a register has
//! lanes, one per lane, from the image through the coils and back.

use super::super::super::space::{C32, Coils};
use super::{Dft, Kind};
use crate::kernels::fft::lanes::Cx;
use crate::kernels::fft::lines::{Layout, Lines, Shared};
use crate::kernels::simd::{Job, Line, Vf, floats, lanes};
use std::ops::Range;

/// The planes one output plane reads: `(sets, coils, h, w)` maps, `(sets, h, w)` image, and the
/// weights in [`Dft::lanes`]' order.
#[derive(Clone, Copy)]
pub struct Planes<'a> {
    pub maps: Option<&'a [C32]>,
    pub x: &'a [C32],
    pub w: &'a [f32],
    pub kind: Kind,
    /// A phase `(sets, n)` of each set's transform, in the weights' order.
    pub turns: Option<&'a [C32]>,
}

/// One thread's tiles, `(sets, line)` for `x` and `acc`.
pub struct Buffers {
    x: Vec<Line>,
    s: Vec<Line>,
    line: Vec<Line>,
    /// The transforms of the sets under their phases.
    sum: Vec<Line>,
    acc: Vec<Line>,
}

impl Buffers {
    pub fn new(c: &Coils) -> Self {
        let zero = |n: usize| vec![Line::default(); n * c.grid.h.max(c.grid.w) * lanes() / 8];
        Buffers {
            x: zero(c.sets),
            s: zero(1),
            line: zero(1),
            sum: zero(1),
            acc: zero(c.sets),
        }
    }
}

/// What a tile job does.
pub enum What<'a> {
    /// The whole operator on `held` lines from `first`, for weights alike along one axis.
    Lines((usize, usize), Shared),
    /// Any weights: `F_h^-1 W F S x` of one coil into its plane, all but the way back along rows,
    /// whose elements are left in the transform's order.
    Coil(usize, &'a mut [C32]),
    /// That way back along `held` rows from `first` of every coil image, combined.
    Back((usize, usize), &'a [C32], Shared),
}

pub struct Tile<'a> {
    pub c: &'a Coils,
    pub d: &'a Dft,
    pub p: Planes<'a>,
    pub b: &'a mut Buffers,
    pub what: What<'a>,
}

impl Job for Tile<'_> {
    #[inline(always)]
    fn run<V: Vf>(self) {
        let Tile { c, d, p, b, what } = self;
        let (h, w, hw) = (c.grid.h, c.grid.w, c.grid.plane());
        let across = p.kind == Kind::Cols;
        let (plan, n) = if across { (&d.cols, h) } else { (&d.rows, w) };
        let z = plan.lines();
        let kind = if across {
            Layout::Cols(w)
        } else {
            Layout::Rows(w)
        };
        let of = |first, held| Lines {
            kind,
            n,
            first,
            held,
        };
        match what {
            What::Lines((first, held), out) => {
                let at = of(first, held);
                for m in 0..c.sets {
                    at.gather::<V>(&p.x[m * hw..][..hw], &mut b.x[m * z..][..z]);
                }
                b.acc.fill(Line::default());
                for coil in 0..c.coils {
                    let here = (&at, coil, z);
                    if let Some(turns) = p.turns {
                        b.sum[..z].fill(Line::default());
                        for (m, t) in turns.chunks_exact(n).enumerate() {
                            expand::<V>(c, &p, b, here, m..m + 1);
                            plan.forward(&mut b.line[..z]);
                            turn::<V, false>(&mut b.line[..z], t, &mut b.sum[..z]);
                        }
                        weigh::<V, false>(&mut b.sum[..z], &p.w[..n]);
                        for (m, t) in turns.chunks_exact(n).enumerate() {
                            turn::<V, true>(&mut b.sum[..z], t, &mut b.line[..z]);
                            plan.back(&mut b.line[..z]);
                            combine::<V>(c, &p, b, here, m..m + 1);
                        }
                        continue;
                    }
                    expand::<V>(c, &p, b, (&at, coil, z), 0..c.sets);
                    let line = &mut b.line[..z];
                    plan.forward(line);
                    weigh::<V, false>(line, &p.w[..n]);
                    plan.back(line);
                    combine::<V>(c, &p, b, (&at, coil, z), 0..c.sets);
                }
                put::<V>(c, b, (&at, z), out);
            }
            What::Coil(coil, y) => {
                assert_eq!(y.len(), hw);
                let to = Shared(y.as_mut_ptr());
                for first in (0..h).step_by(V::L) {
                    let at = of(first, V::L.min(h - first));
                    for m in 0..c.sets {
                        at.gather::<V>(&p.x[m * hw..][..hw], &mut b.x[m * z..][..z]);
                    }
                    expand::<V>(c, &p, b, (&at, coil, z), 0..c.sets);
                    plan.forward(&mut b.line[..z]);
                    // SAFETY: `y` is this job's own `h w` elements.
                    unsafe { at.scatter::<V>(&b.line[..z], to) };
                }
                let line = &mut b.line[..d.cols.lines()];
                for (first, g) in (0..w).step_by(V::L).zip(p.w.chunks(h * V::L)) {
                    let held = V::L.min(w - first);
                    let at = Lines {
                        kind: Layout::Cols(w),
                        n: h,
                        first,
                        held,
                    };
                    at.gather::<V>(y, line);
                    d.cols.forward(line);
                    weigh::<V, true>(line, g);
                    d.cols.back(line);
                    let own = Shared(y.as_mut_ptr());
                    // SAFETY: `y` is this job's own.
                    unsafe { at.scatter::<V>(line, own) };
                }
            }
            What::Back((first, held), y, out) => {
                let at = of(first, held);
                b.acc.fill(Line::default());
                for coil in 0..c.coils {
                    at.gather::<V>(&y[coil * hw..][..hw], &mut b.line[..z]);
                    plan.back(&mut b.line[..z]);
                    if let Some(s) = p.maps {
                        at.gather::<V>(&s[coil * hw..][..hw], &mut b.s[..z]);
                    }
                    combine::<V>(c, &p, b, (&at, coil, z), 0..c.sets);
                }
                put::<V>(c, b, (&at, z), out);
            }
        }
    }
}

/// `line = sum_m S_m x_m` of a coil over `sets`; one set's maps stay in `b.s` for [`combine`].
#[inline(always)]
fn expand<V: Vf>(
    c: &Coils,
    p: &Planes,
    b: &mut Buffers,
    (at, coil, z): (&Lines, usize, usize),
    sets: Range<usize>,
) {
    let hw = c.grid.plane();
    let Some(s) = p.maps else {
        b.line[..z].copy_from_slice(&b.x[..z]);
        return;
    };
    for m in sets.clone() {
        at.gather::<V>(&s[(m * c.coils + coil) * hw..][..hw], &mut b.s[..z]);
        let (s, x) = (floats(&mut b.s[..z]), floats(&mut b.x[m * z..][..z]));
        let y = floats(&mut b.line[..z]);
        for ((y, s), x) in (y.chunks_exact_mut(2 * V::L))
            .zip(s.chunks_exact(2 * V::L))
            .zip(x.chunks_exact(2 * V::L))
        {
            // SAFETY: chunks of `2 L`.
            unsafe {
                let v = Cx::<V>::load(s.as_ptr()).times(Cx::load(x.as_ptr()));
                let v = if m == sets.start {
                    v
                } else {
                    v.plus(Cx::load(y.as_ptr()))
                };
                v.store(y.as_mut_ptr());
            }
        }
    }
}

/// `acc_m += conj(S_m) line` of a coil for each of `sets`.
#[inline(always)]
fn combine<V: Vf>(
    c: &Coils,
    p: &Planes,
    b: &mut Buffers,
    (at, coil, z): (&Lines, usize, usize),
    sets: Range<usize>,
) {
    let hw = c.grid.plane();
    let Some(s) = p.maps else {
        b.acc[..z].copy_from_slice(&b.line[..z]);
        return;
    };
    for m in sets {
        if c.sets > 1 {
            at.gather::<V>(&s[(m * c.coils + coil) * hw..][..hw], &mut b.s[..z]);
        }
        let (s, y) = (floats(&mut b.s[..z]), floats(&mut b.line[..z]));
        let o = floats(&mut b.acc[m * z..][..z]);
        for ((o, s), y) in (o.chunks_exact_mut(2 * V::L))
            .zip(s.chunks_exact(2 * V::L))
            .zip(y.chunks_exact(2 * V::L))
        {
            // SAFETY: chunks of `2 L`.
            unsafe {
                let (s, y) = (Cx::<V>::load(s.as_ptr()), Cx::<V>::load(y.as_ptr()));
                let v = Cx::<V>::load(o.as_ptr());
                let re = s.0.madd(y.0, s.1.madd(y.1, v.0));
                let im = s.0.madd(y.1, s.1.nmadd(y.0, v.1));
                Cx(re, im).store(o.as_mut_ptr());
            }
        }
    }
}

/// The sums into the output planes.
#[inline(always)]
fn put<V: Vf>(c: &Coils, b: &Buffers, (at, z): (&Lines, usize), out: Shared) {
    for m in 0..c.sets {
        // SAFETY: plane `m` of the `sets h w` elements at `out`; each job has its own lines.
        unsafe {
            let plane = Shared(out.0.add(m * c.grid.plane()));
            at.scatter::<V>(&b.acc[m * z..][..z], plane);
        }
    }
}

/// `y[k] += x[k] t[k]` in every lane, or `y[k] = x[k] conj(t[k])` when `BACK`.
#[inline(always)]
fn turn<V: Vf, const BACK: bool>(x: &mut [Line], t: &[C32], y: &mut [Line]) {
    let (x, y) = (floats(x), floats(y));
    for ((x, y), t) in (x.chunks_exact(2 * V::L))
        .zip(y.chunks_exact_mut(2 * V::L))
        .zip(t)
    {
        let im = if BACK { -t.im } else { t.im };
        // SAFETY: chunks of `2 L`.
        unsafe {
            let v = Cx::<V>::load(x.as_ptr()).times(Cx(V::splat(t.re), V::splat(im)));
            let v = if BACK {
                v
            } else {
                v.plus(Cx::load(y.as_ptr()))
            };
            v.store(y.as_mut_ptr());
        }
    }
}

/// Value `k` of every lane times `w[k]`, or of lane `l` times `w[k L + l]` when `EACH`.
#[inline(always)]
fn weigh<V: Vf, const EACH: bool>(x: &mut [Line], w: &[f32]) {
    let step = if EACH { V::L } else { 1 };
    for (x, w) in floats(x)
        .chunks_exact_mut(2 * V::L)
        .zip(w.chunks_exact(step))
    {
        // SAFETY: chunks of `2 L`, and of `L` when `EACH`.
        unsafe {
            let g = if EACH {
                V::load(w.as_ptr())
            } else {
                V::splat(w[0])
            };
            let v = Cx::<V>::load(x.as_ptr());
            Cx(v.0.mul(g), v.1.mul(g)).store(x.as_mut_ptr());
        }
    }
}
