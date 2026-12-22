//! [`Ops`] on host slices: blocks are independent, so they run on `scoped_par` and their result
//! depends on neither the thread count nor the batch. Grams, eigenvalues and the projector are
//! float64.

use super::Ops;
use super::tiles::Tiling;
use crate::core::error::Result;
use crate::core::scoped_par::{map_runs, threads_for, try_for_each_owned};
use crate::kernels::linalg::{C64, Eigh};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, CpuWeights};

/// One block's eigendecomposition of `M^H M`, `M` `(pixels, frames)` row-major.
pub(super) struct Block {
    e: usize,
    eig: Eigh,
    g: Vec<C64>,
    /// The singular values' squares, ascending.
    pub w: Vec<f64>,
    pub v: Vec<C64>,
}

impl Block {
    pub(super) fn new(e: usize) -> Self {
        Block {
            e,
            eig: Eigh::new(e),
            g: vec![C64::default(); e * e],
            w: vec![0.0; e],
            v: vec![C64::default(); e * e],
        }
    }

    /// A non-finite block leaves NaN, as the device does, for the solver's gate to see.
    pub(super) fn run(&mut self, m: &[C32]) {
        let e = self.e;
        self.g.fill(C64::default());
        for row in m.chunks_exact(e) {
            for i in 0..e {
                let a = C64::new(f64::from(row[i].re), -f64::from(row[i].im));
                for j in 0..=i {
                    self.g[i * e + j] += a * C64::new(f64::from(row[j].re), f64::from(row[j].im));
                }
            }
        }
        if self.eig.run(&self.g, &mut self.w, &mut self.v).is_err() {
            self.w.fill(f64::NAN);
            self.v.fill(C64::new(f64::NAN, f64::NAN));
        }
    }

    fn singular(&self, j: usize) -> f64 {
        let l = self.w[j];
        (if l < 0.0 { 0.0 } else { l }).sqrt()
    }

    /// `M <- M V diag(max(0, 1 - t / s)) V^H`.
    fn shrink(&self, t: f64, m: &mut [C32]) {
        let e = self.e;
        let mut p = vec![C64::default(); e * e];
        for j in 0..e {
            let s = self.singular(j);
            let g = if s > t { (s - t) / s } else { 0.0 };
            let g = if s.is_nan() { f64::NAN } else { g };
            for r in 0..e {
                let a = self.v[r * e + j] * g;
                for c in 0..e {
                    p[r * e + c] += a * self.v[c * e + j].conj();
                }
            }
        }
        let mut row = vec![C32::default(); e];
        for m in m.chunks_exact_mut(e) {
            row.copy_from_slice(m);
            for (c, out) in m.iter_mut().enumerate() {
                let mut acc = C64::default();
                for (r, x) in row.iter().enumerate() {
                    acc += C64::new(f64::from(x.re), f64::from(x.im)) * p[r * e + c];
                }
                *out = C32::new(acc.re as f32, acc.im as f32);
            }
        }
    }
}

/// The offsets in one item of block `(i, j)`'s pixels, in the order of its matrix's rows.
fn pixels(t: &Tiling, (i, j): (usize, usize)) -> impl Iterator<Item = usize> + use<> {
    let ((h, w), (bh, bw), (sh, sw)) = (t.plane, t.block, t.shift);
    let (rows, cols) = (bh.min(h - i * bh), bw.min(w - j * bw));
    (0..rows).flat_map(move |r| {
        (0..cols).map(move |c| (sh + i * bh + r) % h * w + (sw + j * bw + c) % w)
    })
}

impl CpuSpace<'_> {
    fn frames_of(&self, t: &Tiling, len: usize) -> Result<usize> {
        let n = t.frames * t.plane.0 * t.plane.1;
        super::shared::same("low rank", len, self.items() * n)?;
        Ok(n)
    }
}

impl CpuSpace<'_> {
    /// `y[r] = sum_c at(r, c) x[c]` over the planes of every item.
    fn mix(
        &self,
        at: impl Fn(usize, usize) -> C32 + Sync,
        (rows, cols): (usize, usize),
        (h, w): (usize, usize),
        x: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let (x, y, hw) = (x.get(), y.get_mut()?, h * w);
        super::shared::same("mix input", x.len(), self.items() * cols * hw)?;
        super::shared::same("mix output", y.len(), self.items() * rows * hw)?;
        let threads = threads_for(8 * (x.len() + y.len()), self.threads());
        let planes: Vec<(usize, &mut [C32])> = y.chunks_mut(hw.max(1)).enumerate().collect();
        try_for_each_owned(planes, threads, |(q, y)| {
            let (item, r) = (q / rows, q % rows);
            y.fill(C32::default());
            for c in 0..cols {
                let a = at(r, c);
                let x = &x[(item * cols + c) * hw..][..hw];
                y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
            }
            Ok::<(), crate::core::error::Error>(())
        })
    }
}

impl Ops for CpuSpace<'_> {
    fn svt(
        &self,
        tiles: &Tiling,
        t: &CpuScalars,
        _: &mut CpuVector,
        x: &mut CpuVector,
    ) -> Result<()> {
        let x = x.get_mut()?;
        let n = self.frames_of(tiles, x.len())?;
        let ((h, w), (bh, _), sh) = (tiles.plane, tiles.block, tiles.shift.0);
        let (down, across) = tiles.grid();
        let threads = threads_for(16 * std::mem::size_of_val(x), self.threads());
        // The blocks of one row of blocks share their image rows, which no other row touches.
        let mut groups: Vec<(usize, usize, Vec<&mut [C32]>)> = Vec::new();
        for (item, x) in x.chunks_mut(n.max(1)).enumerate() {
            let first = groups.len();
            groups.extend((0..down).map(|i| (item, i, Vec::new())));
            let mut rows: Vec<Vec<(usize, &mut [C32])>> = (0..down).map(|_| Vec::new()).collect();
            for (q, row) in x.chunks_mut(w).enumerate() {
                let (frame, r) = (q / h, q % h);
                let at = (r + h - sh) % h;
                let ro = at % bh;
                rows[at / bh].push((ro * tiles.frames + frame, row));
            }
            for (i, mut r) in rows.into_iter().enumerate() {
                r.sort_by_key(|r| r.0);
                groups[first + i].2 = r.into_iter().map(|r| r.1).collect();
            }
        }
        let e = tiles.frames;
        try_for_each_owned(groups, threads, |(item, _, mut rows)| {
            let (mut block, thr) = (Block::new(e), t.at(item));
            let mut m = Vec::new();
            for j in 0..across {
                let (bw, left) = (tiles.block.1.min(w - j * tiles.block.1), j * tiles.block.1);
                let col = |k: usize| (tiles.shift.1 + left + k) % w;
                m.clear();
                for r in rows.chunks_exact(e) {
                    for k in 0..bw {
                        m.extend(r.iter().map(|r| r[col(k)]));
                    }
                }
                block.run(&m);
                block.shrink(thr, &mut m);
                for (r, rows) in rows.chunks_exact_mut(e).enumerate() {
                    for k in 0..bw {
                        for (f, row) in rows.iter_mut().enumerate() {
                            row[col(k)] = m[(r * bw + k) * e + f];
                        }
                    }
                }
            }
            Ok::<(), crate::core::error::Error>(())
        })
    }

    fn block_nuclear(
        &self,
        tiles: &Tiling,
        _: &mut CpuVector,
        x: &CpuVector,
        out: &CpuScalars,
    ) -> Result<()> {
        let x = x.get();
        let n = self.frames_of(tiles, x.len())?;
        let (e, plane) = (tiles.frames, tiles.plane.0 * tiles.plane.1);
        let (down, across) = tiles.grid();
        let parts: Vec<(usize, usize)> = (0..self.items())
            .flat_map(|item| (0..down * across).map(move |b| (item, b)))
            .collect();
        let sums = map_runs(&parts, threads_for(16 * x.len(), self.threads()), |run| {
            let (mut block, mut m) = (Block::new(e), Vec::new());
            (run.iter())
                .map(|&(item, b)| {
                    m.clear();
                    for p in pixels(tiles, (b / across, b % across)) {
                        m.extend((0..e).map(|f| x[item * n + f * plane + p]));
                    }
                    block.run(&m);
                    (0..e).map(|j| block.singular(j)).sum::<f64>()
                })
                .collect::<Vec<_>>()
        });
        let mut acc = vec![0.0; self.items()];
        for (&(item, _), v) in parts.iter().zip(sums.iter().flatten()) {
            acc[item] += v;
        }
        acc.iter().enumerate().for_each(|(i, &v)| out.put(i, v));
        Ok(())
    }

    fn mix_frames(
        &self,
        m: &CpuWeights,
        (rows, cols): (usize, usize),
        plane: (usize, usize),
        x: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let m = m.get();
        super::shared::same("mix matrix", m.len(), 2 * rows * cols)?;
        let at = |r: usize, c: usize| C32::new(m[2 * (r * cols + c)], m[2 * (r * cols + c) + 1]);
        self.mix(at, (rows, cols), plane, x, y)
    }

    fn mix_basis(
        &self,
        m: &CpuVector,
        (rows, cols): (usize, usize),
        adjoint: bool,
        plane: (usize, usize),
        x: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let m = m.get();
        super::shared::same("mix matrix", m.len(), rows * cols)?;
        let at = |r: usize, c: usize| {
            if adjoint {
                m[c * rows + r].conj()
            } else {
                m[r * cols + c]
            }
        };
        self.mix(at, (rows, cols), plane, x, y)
    }
}
