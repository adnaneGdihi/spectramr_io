//! `S^H F^H W F S` of the CPU space in one pass over the maps.
//!
//! Where a weight plane is constant along one axis, as the mask of a line trajectory is, the DFT
//! pair along that axis cancels and every line along the other axis is a problem of its own: a
//! coil's line of `S x` is transformed, weighed, transformed back and added to the output while it
//! is in L1. No coil image is written. Any other plane keeps its coil images, whose rows are
//! transformed as they are expanded and as they are combined.
//!
//! Which way a plane goes depends on its own weights, and a line is written by one thread that
//! adds its coils in order, so neither the batch nor the thread count changes a bit.

use super::super::space::{C32, Coils, Lead};
use super::{CpuSpace, CpuVector, CpuWeights, same};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};

#[path = "space_cpu_lines.rs"]
mod lines;
use lines::{Buffers, Pair, Planes, Shared, TILE};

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
        p.chunks(n.max(1)).map(|p| Kind::of(p, w)).collect()
    }

    fn of(p: &[f32], w: usize) -> Self {
        if p.chunks(w).all(|r| r == &p[..w]) {
            Kind::Rows
        } else if p.chunks(w).all(|r| r.iter().all(|v| *v == r[0])) {
            Kind::Cols
        } else {
            Kind::Full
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
        let kinds = Kind::all(&out, h * wd, wd);
        CpuWeights::Dft(out, kinds)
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
        let CpuWeights::Dft(w, kinds) = w else {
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
        same("weights", w.len(), lead.items * lead.frames * hw)?;
        same("image", x.len(), self.items * c.image())?;
        same("image", out.len(), x.len())?;
        same("coil data", y.len(), self.items * c.data())?;
        let own = c.sets * c.coils * hw;
        let of = |q: usize| {
            let (i, f) = (q / frames, q % frames);
            let (s, k) = (c.maps.at(i, f) * own, lead.at(i, f));
            Planes {
                maps: maps.map(|m| &m[s..s + own]),
                x: &x[q * c.sets * hw..][..c.sets * hw],
                w: &w[k * hw..][..hw],
                kind: kinds[k],
            }
        };
        let (rows, cols) = (Pair::new(c.grid.w), Pair::new(c.grid.h));
        let t = threads_for(16 * size_of_val(y), self.threads);
        if (0..self.items * frames).any(|q| of(q).kind == Kind::Full) {
            try_for_each_run(y, hw, t, |first, run| {
                let mut b = Buffers::new(c, &rows, &cols);
                for (k, p) in run.chunks_mut(hw).enumerate() {
                    let at = first + k;
                    let planes = of(at / c.coils);
                    if planes.kind == Kind::Full {
                        b.coil(c, &planes, at % c.coils, p);
                    }
                }
                Result::Ok(())
            })?;
        }
        let y = &*y;
        // Runs of lines that one thread takes: rows of an image plane, or a tile of its columns.
        let mut jobs = Vec::new();
        for (q, planes) in out.chunks_mut(c.sets * hw).enumerate() {
            let at = Shared(planes.as_mut_ptr());
            let (lines, step) = match of(q).kind {
                Kind::Cols => (c.grid.w, TILE),
                _ => (c.grid.h, 1),
            };
            jobs.extend(
                (0..lines)
                    .step_by(step)
                    .map(|l| (q, l, step.min(lines - l), at)),
            );
        }
        try_for_each_run(&mut jobs, 1, t, |_, run| {
            let mut b = Buffers::new(c, &rows, &cols);
            for &mut (q, line, n, at) in run {
                let p = of(q);
                let coils = &y[q * c.coils * hw..][..c.coils * hw];
                b.acc.fill(C32::default());
                match p.kind {
                    Kind::Rows => b.row(c, &p, line),
                    Kind::Cols => b.tile(c, &p, (line, n)),
                    Kind::Full => b.back(c, &p, coils, line),
                }
                // SAFETY: the jobs of a plane name disjoint lines of it, which `put` stays in, and
                // the borrow of `out` they were cut from outlives this call.
                unsafe { b.put(c, p.kind, (line, n), at) };
            }
            Ok(())
        })
    }
}
