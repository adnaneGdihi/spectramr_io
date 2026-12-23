//! `S^H F^H W F S` of the CPU space in one pass over the maps.
//!
//! Where a weight plane is constant along one axis, as the mask of a line trajectory is, the DFT
//! pair along that axis cancels and every line along the other axis is a problem of its own: a tile
//! of them goes through every coil without leaving the cache, and no coil image is written. Any
//! other plane keeps its coil images, transformed along the rows as they are expanded and combined.
//!
//! Which way a plane goes depends on its own weights, a line is written by one thread that adds its
//! coils in order, and a lane does not see the others: neither the batch nor the thread count
//! changes a bit.

use super::super::space::{C32, Coils, Lead};
use super::{CpuSpace, CpuVector, CpuWeights, same};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};

use crate::kernels::fft::lanes::Lanes;
use crate::kernels::fft::lines::Shared;
use crate::kernels::simd;

#[path = "space_cpu_tiles.rs"]
mod tiles;
use tiles::{Buffers, Planes, Tile, What};

/// Weight planes in the DFT's order.
pub struct Dft {
    pub w: Vec<f32>,
    /// Those the operator reads, over the size of its transform: the one line of a plane of
    /// [`Kind::Rows`] or [`Kind::Cols`] in the order of its [`Lanes`], and any other plane in the
    /// order of both, a tile of columns after the other, `(tile, h, lanes)`.
    lanes: Vec<f32>,
    kinds: Vec<Kind>,
    rows: Lanes,
    cols: Lanes,
    turns: Option<Turns>,
}

/// A phase `(sets, n)` on each set's transform along one axis: the sets no longer add up before it.
/// The operator then does the planes of `kind` alone and leaves the others as they are.
struct Turns {
    kind: Kind,
    lanes: Vec<C32>,
}

/// Along which axis the lines of a weight plane run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// All rows alike: 1-D transforms along the rows.
    Rows,
    /// All columns alike.
    Cols,
    Full,
}

impl Kind {
    /// Of each `w`-wide plane of `n` weights.
    pub fn all(p: &[f32], n: usize, w: usize) -> Vec<Self> {
        p.chunks(n.max(1))
            .map(|p| match (Kind::Rows.holds(p, w), Kind::Cols.holds(p, w)) {
                (true, _) => Kind::Rows,
                (_, true) => Kind::Cols,
                _ => Kind::Full,
            })
            .collect()
    }

    /// Whether the `w`-wide plane `p` is of this kind; a constant one is of each.
    fn holds(self, p: &[f32], w: usize) -> bool {
        match self {
            Kind::Rows => p.chunks(w).all(|r| r == &p[..w]),
            Kind::Cols => p.chunks(w).all(|r| r.iter().all(|v| *v == r[0])),
            Kind::Full => true,
        }
    }
}

impl CpuWeights<'_> {
    /// The centred planes `w` in the DFT's order, squared when `square`.
    pub(super) fn dft(w: &[f32], (h, wd): (usize, usize), square: bool) -> Self {
        let mut out = Vec::with_capacity(w.len());
        for p in w.chunks((h * wd).max(1)) {
            for i in 0..h {
                let row = &p[(i + h / 2) % h * wd..][..wd];
                let (before, from) = row.split_at(wd / 2);
                let keep = |v: &f32| if square { v * v } else { *v };
                out.extend(from.iter().chain(before).map(keep));
            }
        }
        CpuWeights::Dft(Box::new(Dft::new(out, (h, wd))))
    }

    /// The squares of the centred planes `w` with a phase `turns (sets, n)` in the DFT's order on
    /// the transform of each set along `w` or `h`, and how many planes the operator then does.
    pub(super) fn turned(
        w: &[f32],
        (h, wd): (usize, usize),
        turns: &[C32],
        along_w: bool,
    ) -> (Self, usize) {
        let CpuWeights::Dft(mut d) = Self::dft(w, (h, wd), true) else {
            unreachable!("dft makes Dft")
        };
        let kind = if along_w { Kind::Rows } else { Kind::Cols };
        for (k, p) in d.kinds.iter_mut().zip(d.w.chunks((h * wd).max(1))) {
            *k = if kind.holds(p, wd) { kind } else { Kind::Full };
        }
        d.fill((h, wd));
        let line = if along_w { &d.rows } else { &d.cols };
        let own = |t: &[C32]| line.order().iter().map(|&k| t[k]).collect::<Vec<_>>();
        let lanes = turns.chunks(line.order().len()).flat_map(own).collect();
        d.turns = Some(Turns { kind, lanes });
        let done = d.kinds.iter().filter(|k| **k == kind).count();
        (CpuWeights::Dft(d), done)
    }
}

impl Dft {
    fn new(w: Vec<f32>, (h, wd): (usize, usize)) -> Self {
        let (kinds, rows, cols) = (Kind::all(&w, h * wd, wd), Lanes::new(wd), Lanes::new(h));
        let mut d = Dft {
            lanes: vec![0.0; kinds.len() * Dft::plane((h, wd))],
            w,
            kinds,
            rows,
            cols,
            turns: None,
        };
        d.fill((h, wd));
        d
    }

    /// `lanes` from the weights and their kinds.
    fn fill(&mut self, (h, wd): (usize, usize)) {
        let Dft {
            w,
            lanes,
            kinds,
            rows,
            cols,
            ..
        } = self;
        let l = simd::lanes();
        let planes = lanes.chunks_mut(Dft::plane((h, wd))).zip(w.chunks(h * wd));
        for ((o, p), kind) in planes.zip(&*kinds) {
            let line = |o: &mut [f32], order: &[usize], step: usize| {
                let scale = 1.0 / order.len() as f32;
                (o.iter_mut().zip(order)).for_each(|(o, k)| *o = p[k * step] * scale);
            };
            match kind {
                Kind::Rows => line(o, rows.order(), 1),
                Kind::Cols => line(o, cols.order(), wd),
                Kind::Full => {
                    let scale = 1.0 / (h * wd) as f32;
                    for (tile, cs) in o.chunks_mut(h * l).zip(rows.order().chunks(l)) {
                        for (o, r) in tile.chunks_mut(l).zip(cols.order()) {
                            (o.iter_mut().zip(cs)).for_each(|(o, c)| *o = p[r * wd + c] * scale);
                        }
                    }
                }
            }
        }
    }

    /// Elements of a plane of `lanes`: whole tiles.
    fn plane((h, w): (usize, usize)) -> usize {
        h * w.next_multiple_of(simd::lanes())
    }
}

impl<'a> CpuSpace<'a> {
    /// `out = S^H F^H W F S x`; `y` holds the coil images of the planes that need them.
    pub(super) fn normal(
        &self,
        c: &Coils,
        maps: Option<&CpuVector<'a>>,
        (w, lead): (&CpuWeights<'a>, Lead),
        x: &CpuVector<'a>,
        (y, out): (&mut CpuVector<'a>, &mut CpuVector<'a>),
    ) -> Result<()> {
        let CpuWeights::Dft(d) = w else {
            return Err(Error::Runtime("gram takes the weights of dft_order".into()));
        };
        let maps = maps.map(CpuVector::get);
        same(
            "coil maps",
            maps.map_or(c.maps_len(), <[_]>::len),
            c.maps_len(),
        )?;
        let (x, y, out) = (x.get(), y.get_mut()?, out.get_mut()?);
        let (hw, frames) = (c.grid.plane(), c.grid.frames);
        same("weights", d.w.len(), lead.items * lead.frames * hw)?;
        same("image", x.len(), self.items * c.image())?;
        same("image", out.len(), x.len())?;
        same("coil data", y.len(), self.items * c.data())?;
        let (own, plane) = (c.sets * c.coils * hw, Dft::plane((c.grid.h, c.grid.w)));
        let of = |q: usize| {
            let (i, f) = (q / frames, q % frames);
            let (s, k) = (c.maps.at(i, f) * own, lead.at(i, f));
            Planes {
                maps: maps.map(|m| &m[s..s + own]),
                x: &x[q * c.sets * hw..][..c.sets * hw],
                w: &d.lanes[k * plane..][..plane],
                kind: d.kinds[k],
                turns: d.turns.as_ref().map(|t| &t.lanes[..]),
            }
        };
        let taken = |q: usize| d.turns.as_ref().is_none_or(|t| of(q).kind == t.kind);
        let full = |q: usize| of(q).kind == Kind::Full && d.turns.is_none();
        let t = threads_for(16 * size_of_val(y), self.threads);
        if (0..self.items * frames).any(full) {
            try_for_each_run(y, hw, t, |first, run| {
                let mut b = Buffers::new(c);
                for (k, y) in run.chunks_mut(hw).enumerate() {
                    let (q, coil) = ((first + k) / c.coils, (first + k) % c.coils);
                    let p = of(q);
                    if full(q) {
                        let (b, what) = (&mut b, What::Coil(coil, y));
                        simd::run(Tile { c, d, p, b, what });
                    }
                }
                Result::Ok(())
            })?;
        }
        let y = &*y;
        // Tiles of lines, each taken by one thread.
        let mut jobs = Vec::new();
        for (q, planes) in (out.chunks_mut(c.sets * hw).enumerate()).filter(|(q, _)| taken(*q)) {
            let at = Shared(planes.as_mut_ptr());
            let lines = match of(q).kind {
                Kind::Cols => c.grid.w,
                _ => c.grid.h,
            };
            let tile = simd::lanes();
            let tiles = (0..lines).step_by(tile);
            jobs.extend(tiles.map(|l| (q, (l, tile.min(lines - l)), at)));
        }
        try_for_each_run(&mut jobs, 1, t, |_, run| {
            let mut b = Buffers::new(c);
            for &mut (q, lines, at) in run {
                let (p, b) = (of(q), &mut b);
                // The jobs of a plane name disjoint lines of it, and the borrow of `out` they were
                // cut from outlives this call: what `Shared` needs.
                let what = match p.kind {
                    Kind::Full => What::Back(lines, &y[q * c.coils * hw..][..c.coils * hw], at),
                    _ => What::Lines(lines, at),
                };
                simd::run(Tile { c, d, p, b, what });
            }
            Ok(())
        })
    }
}
