//! The device half of `solvers/lowrank`: block singular value thresholding through
//! `eigh_jacobi` in float64, and matrices along the frame axis (`lowrank.cu`).

use super::{Arg, CudaSpace, DevScalars, DevVector, DevWeights, Launch, Module, same, u};
use crate::backend::cuda::eigh_jacobi;
use crate::backend::cuda::runtime::cublas;
use crate::core::error::Result;
use crate::solvers::lowrank::tiles::Tiling;
use crate::solvers::lowrank::{Ops, own_matrix};
use crate::solvers::space::Space;

#[path = "lowrank_dense.rs"]
pub(super) mod dense;
#[path = "lowrank_mirror.rs"]
mod mirror;

pub(crate) static MODULE: Module = Module {
    name: "solvers_lowrank.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("lowrank.cu")
    ),
    kernels: &["lr_gram", "lr_gather", "lr_ortho", "lr_shrink", "lr_sum"],
};

/// Threads of a block in the kernels with shared memory.
const GRAM: u32 = 64;
const SHRINK: u32 = 128;
/// `LR_CHUNK` of the kernels: the pixels of a matrix one block takes.
const CHUNK: usize = 1024;

/// The blocks one matrix is spread over.
fn parts(t: &Tiling) -> usize {
    (t.block.0 * t.block.1).div_ceil(CHUNK)
}

/// Complex64 elements one item's decomposition needs: `G`, `V`, `w` and the parts' sums.
fn svt_work(t: &Tiling) -> usize {
    let (e, b) = (t.frames, t.blocks());
    let sums = if parts(t) > 1 {
        b * parts(t) * e * (e + 1)
    } else {
        0
    };
    // One element of padding aligns the sums.
    b * (4 * e + 1) * e + sums + 1
}

/// The arguments that name a block of a tiling whose matrices have the side `side`.
fn tiling(t: &Tiling, side: usize) -> [Arg; 9] {
    let ((h, w), (bh, bw), (sh, sw), (ah, aw)) = (t.plane, t.block, t.shift, t.area);
    [
        u(side),
        u(h),
        u(w),
        u(bh),
        u(bw),
        u(sh),
        u(sw),
        u(ah),
        u(aw),
    ]
}

impl CudaSpace {
    /// `name` of `module` on a grid of blocks of `block` threads; nothing while measuring.
    pub(super) fn lane(
        &self,
        module: &'static Module,
        name: &str,
        grid: (usize, usize),
        block: u32,
        args: &mut [Arg],
    ) -> Result<()> {
        let Some(l) = &self.l else {
            return Ok(());
        };
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let blocks = (grid.0 as u32, grid.1 as u32);
        Launch::new(module, self.ordinal, l.stream())?.run(name, blocks, block, args)
    }

    /// The Grams of `x`'s blocks, their eigendecomposition, and the offsets in `work` of the
    /// eigenvectors and eigenvalues.
    /// A `side` other than the frames' puts the block's pixels on the Gram's side.
    fn decompose(
        &self,
        t: &Tiling,
        side: usize,
        x: &DevVector,
        work: &DevVector,
    ) -> Result<(u64, u64)> {
        let n = t.frames * t.plane.0 * t.plane.1;
        same("low rank", x.len, self.items * n)?;
        let sized = Tiling { frames: side, ..*t };
        same("low rank work", work.len, self.items * svt_work(&sized))?;
        let (mats, e) = (self.items * t.blocks(), side);
        let (g, v) = (work.ptr, work.ptr + (16 * mats * e * e) as u64);
        let w = v + (16 * mats * e * e) as u64;
        let n = parts(t);
        let sums = w + (8 * mats * e) as u64;
        // Complex128 sums: 16-byte aligned after the float64 eigenvalues.
        let sums = sums.next_multiple_of(16);
        let tri = e * (e + 1) / 2;
        let out = if n > 1 { sums } else { g };
        let mut a = vec![Arg::P(x.ptr), Arg::P(out)];
        a.extend(tiling(t, side));
        a.extend([u(t.blocks()), u(n)]);
        a.extend([u(t.frames), u(usize::from(side != t.frames))]);
        self.lane(&MODULE, "lr_gram", (mats * n, tri), GRAM, &mut a)?;
        if n > 1 {
            let mut a = [Arg::P(sums), Arg::P(g), u(e), u(n)];
            self.lane(&MODULE, "lr_gather", (mats, tri), 1, &mut a)?;
        }
        if let Some(l) = &self.l {
            eigh_jacobi::eigh(true, (self.ordinal, l.stream()), g, w, v, mats, e)?;
        }
        Ok((v, w))
    }
}

impl CudaSpace {
    /// `lr_shrink` with the threshold `t`, or without one the noise rule and its two maps.
    fn shrink_blocks(
        &self,
        tiles: &Tiling,
        t: Option<&DevScalars>,
        maps: Option<(u64, u64)>,
        work: &DevVector,
        x: &mut DevVector,
    ) -> Result<()> {
        // The noise rule takes the smaller side: the pixels' when the frames outnumber them.
        let pixels = tiles.block.0 * tiles.block.1;
        let side = if maps.is_some() {
            tiles.frames.min(pixels)
        } else {
            tiles.frames
        };
        let (v, w) = self.decompose(tiles, side, x, work)?;
        let thr = t.map_or(0, |t| t.ptr);
        let mut a = vec![Arg::P(x.ptr), Arg::P(v), Arg::P(w), Arg::P(thr)];
        a.extend(tiling(tiles, side));
        let n = parts(tiles);
        let (sigma, rank) = maps.unwrap_or((0, 0));
        a.extend([u(tiles.blocks()), u(n), u(usize::from(maps.is_some()))]);
        a.extend([Arg::P(sigma), Arg::P(rank)]);
        a.extend([u(tiles.frames), u(usize::from(side != tiles.frames))]);
        let blocks = (self.items * tiles.blocks() * n, 1);
        self.lane(&MODULE, "lr_shrink", blocks, SHRINK, &mut a)
    }

    fn mix(
        &self,
        (m, own): (u64, bool),
        (rows, cols): (usize, usize),
        adjoint: bool,
        (h, w): (usize, usize),
        x: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        let hw = h * w;
        same("mix input", x.len, self.items() * cols * hw)?;
        same("mix output", y.len, self.items() * rows * hw)?;
        let Some(l) = &self.l else {
            return self.library_room(cublas::WORK_BYTES);
        };
        let work = self.library_work().0;
        // Frames are the columns of the pixels' matrix, so the row-major `m` is `B` as it lies.
        let ld = if adjoint { rows } else { cols };
        for i in 0..self.items {
            let (x, y) = (
                x.ptr + (8 * i * cols * hw) as u64,
                y.ptr + (8 * i * rows * hw) as u64,
            );
            let m = m + (8 * usize::from(own) * i * rows * cols) as u64;
            let (a, b) = ((x, hw), ((m, ld), adjoint));
            cublas::cgemm_by(l, self.ordinal, (hw, rows, cols), a, b, (y, hw), work)?;
        }
        Ok(())
    }
}

impl Ops for CudaSpace {
    fn svt_work(&self, tiles: &Tiling) -> usize {
        svt_work(tiles)
    }

    fn departure(&self, basis: &DevVector, (e, k): (usize, usize), out: &DevScalars) -> Result<()> {
        same("basis", basis.len, e * k)?;
        let mut a = [Arg::P(basis.ptr), u(e), u(k), Arg::P(out.ptr)];
        self.lane(&MODULE, "lr_ortho", (self.items, 1), 1, &mut a)
    }

    fn svt(
        &self,
        tiles: &Tiling,
        t: &DevScalars,
        work: &mut DevVector,
        x: &mut DevVector,
    ) -> Result<()> {
        self.shrink_blocks(tiles, Some(t), None, work, x)
    }

    fn mppca(
        &self,
        tiles: &Tiling,
        work: &mut DevVector,
        x: &mut DevVector,
        maps: (&mut DevVector, &mut DevVector),
    ) -> Result<()> {
        let plane = self.items * tiles.plane.0 * tiles.plane.1;
        same("noise maps", maps.0.len + maps.1.len, 2 * plane)?;
        self.shrink_blocks(tiles, None, Some((maps.0.ptr, maps.1.ptr)), work, x)
    }

    fn block_nuclear(
        &self,
        tiles: &Tiling,
        work: &mut DevVector,
        x: &DevVector,
        out: &DevScalars,
    ) -> Result<()> {
        let (_, w) = self.decompose(tiles, tiles.frames, x, work)?;
        let n = tiles.blocks() * tiles.frames;
        let a = [Arg::P(w), Arg::L(n as u64), u(self.items)];
        self.reduce_in(&MODULE, "lr_sum", n, false, &a, out)
    }

    fn mix_frames(
        &self,
        m: &DevWeights,
        (rows, cols): (usize, usize),
        plane: (usize, usize),
        x: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        same("mix matrix", m.len, 2 * rows * cols)?;
        self.mix((m.ptr, false), (rows, cols), false, plane, x, y)
    }

    fn mix_basis(
        &self,
        m: &DevVector,
        (rows, cols): (usize, usize),
        adjoint: bool,
        plane: (usize, usize),
        x: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        let own = own_matrix(m.len, rows * cols, self.items())?;
        self.mix((m.ptr, own), (rows, cols), adjoint, plane, x, y)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE, &dense::MODULE, &mirror::MODULE];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_lowrank_cuda.py";
    const S: &str = "test_solvers_lowrank3_batch.py";
    &[
        ("solver:cadzow", RelPeak(1e-4), S),
        ("solver:clear", RelPeak(1e-4), S),
        ("solver:hsvd", RelPeak(1e-4), S),
        ("solver:l_plus_s", RelPeak(1e-4), T),
        ("solver:loraks", RelPeak(1e-4), S),
        ("solver:llr", RelPeak(1e-4), T),
        ("solver:mppca", RelPeak(1e-4), S),
        ("solver:mussels", RelPeak(1e-4), S),
        ("solver:nuclear", RelPeak(1e-4), T),
        ("solver:sake", RelPeak(1e-4), "test_solvers_sake.py"),
        ("solver:subspace_cg", RelPeak(1e-4), T),
        ("solver:temporal_fft", RelPeak(1e-4), T),
    ]
};
