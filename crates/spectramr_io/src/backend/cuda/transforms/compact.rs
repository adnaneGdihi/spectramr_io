//! Ordered compaction per row (`compact.cu`): the values a predicate keeps, in order, at the
//! front of each row, and each row's kept count, with no host sync. Otsu's below-threshold
//! borders and the masked statistics are its two predicates.

use super::Dev;
use super::common::{aligned, u};
use super::reduce::Scratch;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};

/// `CP_CHUNK` of `compact.cu`: values per block.
pub(super) const CHUNK: usize = 2048;

/// Scratch bytes of the chunk counts and the kept counts of `rows` rows of `len`.
pub(super) fn bytes(rows: usize, len: usize) -> usize {
    aligned(4 * len.div_ceil(CHUNK) * rows) + aligned(4 * rows)
}

/// The (chunks, rows) grid of the count and scatter kernels.
pub(super) fn grid(rows: usize, len: usize) -> Result<(u32, u32)> {
    let chunks = len.div_ceil(CHUNK).max(1);
    match (u32::try_from(chunks), u32::try_from(rows)) {
        (Ok(c), Ok(r)) if r < 65536 => Ok((c, r)),
        _ => Err(Error::Unsupported(format!(
            "{rows} rows of {len} values exceed one launch"
        ))),
    }
}

/// One compaction's chunk counts and kept counts; [`Compact::scan`] runs between a count kernel
/// and its scatter kernel.
pub(super) struct Compact {
    pub counts: u64,
    pub kept: u64,
    pub chunks: usize,
    pub grid: (u32, u32),
}

impl Compact {
    pub fn new(sc: &mut Scratch, rows: usize, len: usize) -> Result<Self> {
        let grid = grid(rows, len)?;
        let chunks = grid.0 as usize;
        Ok(Compact {
            counts: sc.take(4 * chunks * rows)?,
            kept: sc.take(4 * rows)?,
            chunks,
            grid,
        })
    }

    /// The scan between the count and the scatter.
    pub fn scan(&self, dev: &Dev) -> Result<()> {
        let rows = self.grid.1 as usize;
        let mut a = [
            Arg::P(self.counts),
            u(self.chunks),
            u(rows),
            Arg::P(self.kept),
        ];
        dev.c.run("cp_scan", (self.grid.1, 1), 256, &mut a)
    }
}

/// Scratch bytes of [`masked`] on `rows` rows of `len`.
pub(super) fn masked_bytes(rows: usize, len: usize) -> usize {
    aligned(4 * rows) + bytes(rows, len) + aligned(4 * rows * len)
}

/// Each item's selected values (the mask's non-zero voxels when `flags[item]`, else all) at the
/// front of its row of a new buffer, and their counts: `(values, counts)`.
pub(super) fn masked(
    dev: &Dev,
    sc: &mut Scratch,
    (x, len, rows): (u64, usize, usize),
    flags: &[bool],
) -> Result<(u64, u64)> {
    if dev.mask == 0 {
        return Err(Error::Unsupported(
            "a masked mode reads the batch entry <image>.mask; run it as a device stage \
             (gpu_stage.stage) on a batch that holds it"
                .into(),
        ));
    }
    let f: Vec<u32> = flags.iter().map(|&b| u32::from(b)).collect();
    let tf = sc.take(4 * rows)?;
    dev.l.upload(tf, &f)?;
    let cp = Compact::new(sc, rows, len)?;
    let ll = Arg::L(len as u64);
    let mut a = [
        Arg::P(x),
        ll,
        Arg::P(dev.mask),
        Arg::P(tf),
        u(cp.chunks),
        Arg::P(cp.counts),
    ];
    dev.c.run("mk_count", cp.grid, 256, &mut a)?;
    cp.scan(dev)?;
    let out = sc.take(4 * rows * len)?;
    let mut a = [
        Arg::P(x),
        ll,
        Arg::P(dev.mask),
        Arg::P(tf),
        Arg::P(cp.counts),
        u(cp.chunks),
        Arg::P(out),
    ];
    dev.c.run("mk_scatter", cp.grid, 256, &mut a)?;
    Ok((out, cp.kept))
}
