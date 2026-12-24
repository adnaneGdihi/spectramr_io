//! [`Ops`] on host slices: blocks are independent, so they run on `scoped_par` and their result
//! depends on neither the thread count nor the batch. Grams, eigenvalues and the projector are
//! float64.

use super::Ops;
use super::tiles::Tiling;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{map_runs, threads_for, try_for_each_owned};
use crate::kernels::linalg::eigh::lines;
use crate::kernels::linalg::gram::gram_threads;
use crate::kernels::linalg::mix::mix_threads;
use crate::kernels::linalg::{C64, Eigh, Planes, PlanesMut};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, CpuWeights};

/// One block `(frames, pixels)`, its rows the frames, and the eigendecomposition of `M M^H`.
pub(super) struct Block {
    pub(super) e: usize,
    eig: Eigh,
    g: Vec<C64>,
    /// The singular values' squares, ascending.
    pub(super) w: Vec<f64>,
    v: Vec<C64>,
    pub(super) m: Vec<C32>,
    pub(super) out: Vec<C32>,
}

impl Block {
    pub(super) fn new(e: usize) -> Self {
        Block {
            e,
            eig: Eigh::new(e),
            g: vec![C64::default(); e * e],
            w: vec![0.0; e],
            v: vec![C64::default(); e * e],
            m: Vec::new(),
            out: Vec::new(),
        }
    }

    /// A non-finite block leaves NaN, as the device does, for the solver's gate to see.
    pub(super) fn decompose(&mut self, threads: usize) -> Result<()> {
        let (e, n) = (self.e, self.m.len() / self.e);
        let x = Planes::Complex(&self.m);
        let count = gram_threads(x, (1, e, n), 0..n, None, false, &mut self.g, threads)?;
        self.g.iter_mut().for_each(|g| *g *= count as f64);
        if self.eig.run(&self.g, &mut self.w, &mut self.v).is_err() {
            self.w.fill(f64::NAN);
            self.v.fill(C64::new(f64::NAN, f64::NAN));
        }
        Ok(())
    }

    fn singular(&self, j: usize) -> f64 {
        let l = self.w[j];
        (if l < 0.0 { 0.0 } else { l }).sqrt()
    }

    /// `M <- U diag(max(0, 1 - t / s)) U^H M` into `out`.
    fn shrink(&mut self, t: f64, threads: usize) -> Result<()> {
        let gain = |_, s: f64| {
            let g = if s > t { (s - t) / s } else { 0.0 };
            if s.is_nan() { f64::NAN } else { g }
        };
        self.project(gain, threads)
    }

    /// `out = U diag(gain(j, s_j)) U^H M`.
    pub(super) fn project(
        &mut self,
        gain: impl Fn(usize, f64) -> f64,
        threads: usize,
    ) -> Result<()> {
        let (e, n) = (self.e, self.m.len() / self.e);
        let mut p = vec![C64::default(); e * e];
        let mut vector = vec![C64::default(); e];
        for j in 0..e {
            let g = gain(j, self.singular(j));
            if g == 0.0 {
                continue;
            }
            for (o, row) in vector.iter_mut().zip(self.v.chunks_exact(e)) {
                *o = row[j];
            }
            for (row, v) in p.chunks_exact_mut(e).zip(&vector) {
                lines::add(row, &vector, v * g, true);
            }
        }
        let p: Vec<C32> = (p.iter())
            .map(|z| C32::new(z.re as f32, z.im as f32))
            .collect();
        self.out.resize(self.m.len(), C32::default());
        let (x, y) = (Planes::Complex(&self.m), PlanesMut::Complex(&mut self.out));
        mix_threads(&p, false, x, (1, e, n), e, y, threads)
    }
}

/// The threads inside a block: all of them where it is the only one.
fn within(blocks: usize, threads: usize) -> usize {
    if blocks == 1 { threads } else { 1 }
}

/// The offsets in one item of block `(i, j)`'s pixels, in the order of its matrix's rows.
pub(super) fn pixels(t: &Tiling, (i, j): (usize, usize)) -> impl Iterator<Item = usize> + use<> {
    let ((h, w), (bh, bw), (sh, sw)) = (t.plane, t.block, t.shift);
    let (rows, cols) = (bh.min(t.area.0 - i * bh), bw.min(t.area.1 - j * bw));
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
    /// `y = m x` over the planes of every item, `m` `(rows, cols)`, one for all items or one each.
    fn mix(
        &self,
        m: &[C32],
        (rows, cols): (usize, usize),
        (h, w): (usize, usize),
        x: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let (x, y, hw) = (x.get(), y.get_mut()?, h * w);
        let own = super::own_matrix(m.len(), rows * cols, self.items())?;
        super::shared::same("mix output", y.len(), self.items() * rows * hw)?;
        let threads = threads_for(8 * (x.len() + y.len()), self.threads());
        let shape = (self.items(), cols, hw);
        let (x, y) = (Planes::Complex(x), PlanesMut::Complex(y));
        mix_threads(m, own, x, shape, rows, y, threads)
    }
}

impl Ops for CpuSpace<'_> {
    fn svt_work(&self, _: &Tiling) -> usize {
        0
    }

    fn departure(&self, basis: &CpuVector, (e, k): (usize, usize), out: &CpuScalars) -> Result<()> {
        let b = basis.get();
        super::shared::same("basis", b.len(), e * k)?;
        let wide = |z: C32| C64::new(f64::from(z.re), f64::from(z.im));
        let mut sum = 0.0;
        for (i, j) in (0..k).flat_map(|i| (0..k).map(move |j| (i, j))) {
            let dot: C64 = (0..e)
                .map(|r| wide(b[r * k + i]).conj() * wide(b[r * k + j]))
                .sum();
            sum += (dot - f64::from(u8::from(i == j))).norm_sqr();
        }
        (0..self.items()).for_each(|item| out.put(item, sum.sqrt()));
        Ok(())
    }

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
        let e = tiles.frames;
        let threads = threads_for(16 * std::mem::size_of_val(x), self.threads());
        // The blocks of one row of blocks share their image rows, which no other row touches.
        let mut groups: Vec<(usize, Vec<&mut [C32]>)> = Vec::new();
        for (item, x) in x.chunks_mut(n.max(1)).enumerate() {
            let mut rows: Vec<Vec<(usize, &mut [C32])>> = (0..down).map(|_| Vec::new()).collect();
            for (q, row) in x.chunks_mut(w).enumerate() {
                let (frame, r) = (q / h, q % h);
                let at = (r + h - sh) % h;
                rows[at / bh].push((frame * bh + at % bh, row));
            }
            for mut r in rows {
                r.sort_by_key(|r| r.0);
                groups.push((item, r.into_iter().map(|r| r.1).collect()));
            }
        }
        let within = within(groups.len(), threads);
        try_for_each_owned(groups, threads, |(item, mut rows)| {
            let (mut block, thr) = (Block::new(e), t.at(item));
            // Image rows of this group, frame by frame.
            let tall = rows.len() / e;
            for j in 0..across {
                let (bw, left) = (tiles.block.1.min(w - j * tiles.block.1), j * tiles.block.1);
                // The block's columns, which the plane's edge may cut in two.
                let from = (tiles.shift.1 + left) % w;
                let head = bw.min(w - from);
                block.m.clear();
                for r in &rows {
                    block.m.extend_from_slice(&r[from..from + head]);
                    block.m.extend_from_slice(&r[..bw - head]);
                }
                block.decompose(within)?;
                block.shrink(thr, within)?;
                for (r, out) in rows.iter_mut().zip(block.out.chunks_exact(bw)) {
                    r[from..from + head].copy_from_slice(&out[..head]);
                    r[..bw - head].copy_from_slice(&out[head..]);
                }
                debug_assert_eq!(block.out.len(), e * tall * bw);
            }
            Ok::<(), Error>(())
        })
    }

    fn mppca(
        &self,
        tiles: &Tiling,
        _: &mut CpuVector,
        x: &mut CpuVector,
        (sigma, rank): (&mut CpuVector, &mut CpuVector),
    ) -> Result<()> {
        let x = x.get_mut()?;
        self.frames_of(tiles, x.len())?;
        let plane = self.items() * tiles.plane.0 * tiles.plane.1;
        super::shared::same(
            "noise maps",
            sigma.get().len() + rank.get().len(),
            2 * plane,
        )?;
        let threads = threads_for(16 * std::mem::size_of_val(x), self.threads());
        let maps = (sigma.get_mut()?, rank.get_mut()?);
        super::mp::patches(tiles, self.items(), threads, x, maps)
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
        let threads = threads_for(16 * x.len(), self.threads());
        let within = within(parts.len(), threads);
        let sums = map_runs(&parts, threads, |run| {
            let mut block = Block::new(e);
            (run.iter())
                .map(|&(item, b)| {
                    block.m.clear();
                    for f in 0..e {
                        let frame = &x[item * n + f * plane..][..plane];
                        let at = pixels(tiles, (b / across, b % across));
                        block.m.extend(at.map(|p| frame[p]));
                    }
                    block.decompose(within)?;
                    Ok((0..e).map(|j| block.singular(j)).sum::<f64>())
                })
                .collect::<Vec<Result<f64>>>()
        });
        let mut acc = vec![0.0; self.items()];
        for (&(item, _), v) in parts.iter().zip(sums.into_iter().flatten()) {
            acc[item] += v?;
        }
        acc.iter().enumerate().for_each(|(i, &v)| out.put(i, v));
        Ok(())
    }

    fn mix_frames(
        &self,
        m: &CpuWeights,
        shape: (usize, usize),
        plane: (usize, usize),
        x: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let pairs = m.get().as_chunks::<2>().0;
        let m: Vec<C32> = pairs.iter().map(|p| C32::new(p[0], p[1])).collect();
        self.mix(&m, shape, plane, x, y)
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
        if !adjoint {
            return self.mix(m, (rows, cols), plane, x, y);
        }
        let turned = |m: &[C32]| -> Vec<C32> {
            (0..m.len())
                .map(|k| m[(k % cols) * rows + k / cols].conj())
                .collect()
        };
        let h: Vec<C32> = m.chunks_exact(rows * cols).flat_map(turned).collect();
        self.mix(&h, (rows, cols), plane, x, y)
    }
}
