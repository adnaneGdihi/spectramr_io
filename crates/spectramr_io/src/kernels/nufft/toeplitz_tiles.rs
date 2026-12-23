//! The Toeplitz operator of one image, or of the `s` phased copies of one, on the `(2 N0, 2 N1)`
//! grid: `out = sum_l conj(p_l) crop F^-1 sum_m K_{l m} F pad(p_m x)`, `s = 1` and `p = 1` for the
//! plain one. A tile of columns goes through the forward DFT, the kernel and the way back without
//! leaving the cache, and only the `N0` rows that are ever filled are stored.
//!
//! The DFTs are [`Lanes`]'; a lane does not see the others, so neither the thread count nor the
//! split into tiles changes a bit.

use super::toeplitz_mix::{mix, turn};
use crate::core::error::Result;
use crate::core::scoped_par::try_for_each_run;
use crate::kernels::fft::lanes::Lanes;
use crate::kernels::fft::lines::{Layout, Lines, Shared};
use crate::kernels::simd::{Job, Line, Vf, floats, lanes, run};
use num_complex::Complex;

type C32 = Complex<f32>;

/// The `(2 N0, 2 N1)` grids of a lone image at or above which its passes run threaded.
const ONE_IMAGE_PAR_BYTES: usize = 8 << 20;

/// `s (s + 1) / 2`: the kernels `l <= m`, row by row; `K_{m l}` is the conjugate.
pub fn pairs(s: usize) -> usize {
    s * (s + 1) / 2
}

/// The `(l, m)` of each of the [`pairs`], in their order.
pub fn pair_list(s: usize) -> Vec<(usize, usize)> {
    (0..s).flat_map(|l| (l..s).map(move |m| (l, m))).collect()
}

/// The kernels of one trajectory, tiled for the column pass.
pub struct Tiled {
    image: (usize, usize),
    s: usize,
    rows: Lanes,
    cols: Lanes,
    /// `(tile, k0, pair, 2 L)`, frequencies in the order of the two [`Lanes`].
    k: Vec<Line>,
}

/// One thread's lines: `s` columns, their products at one frequency, and of a tile of rows the
/// phases and the sum over the copies.
struct Buffers {
    z: Vec<Line>,
    sum: Vec<Line>,
    p: Vec<Line>,
    acc: Vec<Line>,
}

impl Tiled {
    /// From the grids `khat(pair)` in natural order.
    pub fn new<'k>(
        image: (usize, usize),
        s: usize,
        khat: impl Fn(usize) -> &'k [C32] + Sync,
        threads: usize,
    ) -> Self {
        let (k0, k1) = (2 * image.0, 2 * image.1);
        let (rows, cols) = (Lanes::new(k1), Lanes::new(k0));
        let (l, np) = (lanes(), pairs(s));
        let step = k0 * np * l / 8;
        let mut k = vec![Line::default(); k1.div_ceil(l) * step];
        let fill = |first: usize, run: &mut [Line]| {
            for (t, tile) in run.chunks_mut(step).enumerate() {
                let tile = floats(tile);
                let at = &rows.order()[(first + t) * l..];
                for pair in 0..np {
                    let g = khat(pair);
                    for (p, r) in cols.order().iter().enumerate() {
                        let o = &mut tile[2 * l * (p * np + pair)..][..2 * l];
                        for (j, c) in at.iter().take(l).enumerate() {
                            let v = g[r * k1 + c];
                            (o[j], o[l + j]) = (v.re, v.im);
                        }
                    }
                }
            }
            Ok::<(), crate::core::error::Error>(())
        };
        // The closure never fails.
        let _ = try_for_each_run(&mut k, step, threads, |first, run| fill(first, run));
        Tiled {
            image,
            s,
            rows,
            cols,
            k,
        }
    }

    /// Elements of the grid [`Tiled::apply`] works in.
    fn grid(&self) -> usize {
        self.s * self.image.0 * 2 * self.image.1
    }

    /// `out` for every image of `x`; `phase(i)` are the `s` planes of image `i`.
    pub fn apply<'p>(
        &self,
        phase: impl Fn(usize) -> Option<&'p [C32]> + Sync,
        x: &[C32],
        out: &mut [C32],
        threads: usize,
    ) -> Result<()> {
        let per = self.image.0 * self.image.1;
        let inside = x.len() < per * threads && 32 * per * self.s >= ONE_IMAGE_PAR_BYTES;
        let (outer, inner) = if inside { (1, threads) } else { (threads, 1) };
        try_for_each_run(out, per, outer, |first, run| {
            let mut g = vec![C32::new(0.0, 0.0); self.grid()];
            let mut b = self.buffers();
            for (i, y) in run.chunks_mut(per).enumerate() {
                let i = first + i;
                self.one(phase(i), &x[i * per..][..per], y, (&mut g, &mut b), inner)?;
            }
            Ok(())
        })
    }

    fn one(
        &self,
        phase: Option<&[C32]>,
        x: &[C32],
        y: &mut [C32],
        (g, own): (&mut [C32], &mut Buffers),
        threads: usize,
    ) -> Result<()> {
        let ((n0, _), k1, l) = (self.image, 2 * self.image.1, lanes());
        let (grid, out) = (Shared(g.as_mut_ptr()), Shared(y.as_mut_ptr()));
        assert_eq!(
            (g.len(), x.len(), y.len()),
            (self.grid(), n0 * k1 / 2, n0 * k1 / 2)
        );
        for pass in [Pass::In, Pass::Mid, Pass::Out] {
            let lines = if matches!(pass, Pass::Mid) { k1 } else { n0 };
            let tile = |first: usize, b: &mut Buffers| {
                run(Tile {
                    t: self,
                    pass,
                    phase,
                    x,
                    g: grid,
                    out,
                    b,
                    at: (first, l.min(lines - first)),
                });
            };
            if threads == 1 {
                (0..lines).step_by(l).for_each(|first| tile(first, own));
                continue;
            }
            let mut tiles: Vec<usize> = (0..lines).step_by(l).collect();
            try_for_each_run(&mut tiles, 1, threads, |_, tiles| {
                let mut b = self.buffers();
                tiles.iter().for_each(|&first| tile(first, &mut b));
                Result::Ok(())
            })?;
        }
        Ok(())
    }

    fn buffers(&self) -> Buffers {
        let n = self.rows.lines().max(self.cols.lines());
        let zero = |k: usize| vec![Line::default(); k];
        Buffers {
            z: zero(n * self.s),
            sum: zero(lanes() / 8 * 2 * self.s),
            p: zero(n),
            acc: zero(n),
        }
    }
}

#[derive(Clone, Copy)]
enum Pass {
    /// Rows of `p_l x` into the grid.
    In,
    /// Columns through the kernels.
    Mid,
    /// Rows back, combined.
    Out,
}

struct Tile<'a> {
    t: &'a Tiled,
    pass: Pass,
    phase: Option<&'a [C32]>,
    x: &'a [C32],
    /// The grids `(s, n0, 2 n1)`, whose lines of this tile no other thread touches in this pass.
    g: Shared,
    out: Shared,
    b: &'a mut Buffers,
    at: (usize, usize),
}

impl Job for Tile<'_> {
    #[inline(always)]
    fn run<V: Vf>(self) {
        let Tile {
            t,
            pass,
            phase,
            x,
            g,
            out,
            b,
            at: (first, held),
        } = self;
        let ((n0, n1), k1) = (t.image, 2 * t.image.1);
        let hw = n0 * n1;
        let part = |n: usize| n * V::L / 8;
        let lines = |kind, n| Lines {
            kind,
            n,
            first,
            held,
        };
        let (image, grid) = (lines(Layout::Rows(n1), n1), lines(Layout::Rows(k1), k1));
        // SAFETY: `l < s`, a grid of the buffer [`Tiled::one`] checked.
        let of = |l: usize| unsafe { Shared(g.0.add(l * n0 * k1)) };
        match pass {
            Pass::In => {
                let z = &mut b.z[..part(k1)];
                for l in 0..t.s {
                    image.gather::<V>(x, &mut z[..part(n1)]);
                    if let Some(p) = phase {
                        image.gather::<V>(&p[l * hw..][..hw], &mut b.p[..part(n1)]);
                        turn::<V, false>(&mut z[..part(n1)], &mut b.p[..part(n1)]);
                    }
                    z[part(n1)..].fill(Line::default());
                    t.rows.forward(z);
                    // SAFETY: this tile's rows of grid `l`.
                    unsafe { grid.scatter::<V>(z, of(l)) };
                }
            }
            Pass::Mid => {
                let col = lines(Layout::Cols(k1), n0);
                let k = part(2 * n0);
                for l in 0..t.s {
                    let z = &mut b.z[l * k..][..k];
                    // SAFETY: this tile's columns of grid `l`.
                    unsafe { col.gather_from::<V>(of(l).0, &mut z[..part(n0)]) };
                    z[part(n0)..].fill(Line::default());
                    t.cols.forward(z);
                }
                let step = pairs(t.s) * k;
                let kernels = &t.k[first / V::L * step..][..step];
                mix::<V>(&mut b.z[..t.s * k], kernels, t.s, &mut b.sum);
                for l in 0..t.s {
                    let z = &mut b.z[l * k..][..k];
                    t.cols.back(z);
                    // SAFETY: as above.
                    unsafe { col.scatter::<V>(&z[..part(n0)], of(l)) };
                }
            }
            Pass::Out => {
                let (z, sum) = (&mut b.z[..part(k1)], &mut b.acc[..part(n1)]);
                for l in 0..t.s {
                    // SAFETY: this tile's rows of grid `l`.
                    unsafe { grid.gather_from::<V>(of(l).0, z) };
                    t.rows.back(z);
                    let Some(p) = phase else { continue };
                    image.gather::<V>(&p[l * hw..][..hw], &mut b.p[..part(n1)]);
                    turn::<V, true>(&mut z[..part(n1)], &mut b.p[..part(n1)]);
                    let acc = floats(sum);
                    if l == 0 {
                        acc.fill(0.0);
                    }
                    (acc.iter_mut().zip(floats(&mut z[..part(n1)]))).for_each(|(a, v)| *a += *v);
                }
                let from = if phase.is_some() { sum } else { z };
                // SAFETY: this tile's rows of the image.
                unsafe { image.scatter::<V>(&from[..part(n1)], out) };
            }
        }
    }
}
