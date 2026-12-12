//! The `otsu` border default of `Affine` on the device (`pad_value::borders_mean` with Otsu,
//! float32 source): the border mean first (`pad.rs`), then per (item, channel) row ITK's
//! threshold, the values below it kept in order, and their pairwise mean over a program the
//! device plans from their count. A row the host refuses writes its code into the item's status.

use super::Dev;
use super::common::{aligned, u};
use super::reduce::Scratch;
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};

const BINS: usize = 128;
/// `OT_CHUNK` of `otsu.cu`: values per block of the ordered compaction.
const CHUNK: usize = 2048;
/// Parts per row of the histogram pass.
const PARTS: usize = 64;

// Codes 1 (non-finite borders) and 2 (empty histogram): transforms::device::affine_check.

fn border_len([nx, ny, nz]: [usize; 3]) -> usize {
    2 * (nx * ny + nx * nz + ny * nz)
}

/// The most pairwise leaves a count of at most `len` values takes (pad.rs bounds it the same way).
fn max_leaf(len: usize) -> usize {
    len.div_ceil(32) + 1
}

pub(super) fn table_bytes(shape: [usize; 5]) -> usize {
    let [b, c, nx, ny, nz] = shape;
    let (rows, len) = (b * c, border_len([nx, ny, nz]));
    let (chunks, ml) = (len.div_ceil(CHUNK), max_leaf(len));
    super::pad::table_bytes(shape)
        + aligned(4 * rows * len)
        + aligned(8 * rows)
        + aligned(4 * BINS * rows)
        + 5 * aligned(4 * rows)
        + aligned(4 * chunks * rows)
        + aligned(4 * rows * len)
        + 2 * aligned(8 * ml * rows)
        + 2 * aligned(4 * rows)
        + aligned(4 * ml * rows)
}

/// `fill[row]` = each row's Otsu border default; `status[k]` = item `k`'s first refused row's
/// code when the caller passed a status vector.
pub(super) fn border_otsu(
    dev: &Dev,
    sc: &mut Scratch,
    x: u64,
    shape: [usize; 5],
    fill: u64,
) -> Result<()> {
    if dev.status == 0 {
        return Err(Error::Unsupported(
            "Affine's Otsu border default checks its data (non-finite or constant borders raise \
             on the host); run it with a status (gpu.transform or gpu_stage.stage), which \
             reports that item"
                .into(),
        ));
    }
    super::pad::border_mean(dev, sc, x, shape, fill)?;
    let [b, c, nx, ny, nz] = shape;
    let (rows, len) = (b * c, border_len([nx, ny, nz]));
    let (chunks, ml) = (len.div_ceil(CHUNK), max_leaf(len));
    let r32 = u32::try_from(rows)
        .map_err(|_| Error::Unsupported(format!("{rows} rows exceed one launch")))?;
    let ll = Arg::L(len as u64);
    let bd = sc.take(4 * rows * len)?;
    let total = rows * len;
    let mut a = [
        Arg::P(x),
        Arg::P(bd),
        u(nx),
        u(ny),
        u(nz),
        ll,
        Arg::L(total as u64),
    ];
    dev.runc("pd_borders", total, &mut a)?;
    let mm = sc.take(8 * rows)?;
    dev.c
        .run("ot_range", (r32, 1), 256, &mut [Arg::P(bd), ll, Arg::P(mm)])?;
    let hist = sc.take(4 * BINS * rows)?;
    dev.l.zero(hist, 4 * BINS * rows)?;
    let parts = len.div_ceil(256).clamp(1, PARTS) as u32;
    let mut a = [Arg::P(bd), ll, Arg::P(mm), Arg::P(hist)];
    dev.c.run("ot_hist", (parts, r32), 256, &mut a)?;
    let (thr, code, nzv) = (sc.take(4 * rows)?, sc.take(4 * rows)?, sc.take(4 * rows)?);
    let (kept, nleaf) = (sc.take(4 * rows)?, sc.take(4 * rows)?);
    let mut a = [Arg::P(mm), Arg::P(hist), u(rows), Arg::P(thr), Arg::P(code)];
    dev.runc("ot_thresh", rows, &mut a)?;
    dev.l.zero(nzv, 4 * rows)?;
    let counts = sc.take(4 * chunks * rows)?;
    let grid = (
        u32::try_from(chunks)
            .map_err(|_| Error::Unsupported(format!("{len} border voxels exceed one launch")))?,
        r32,
    );
    let mut a = [
        Arg::P(bd),
        ll,
        Arg::P(thr),
        Arg::P(code),
        u(chunks),
        Arg::P(counts),
        Arg::P(nzv),
    ];
    dev.c.run("ot_count", grid, 256, &mut a)?;
    let (leaf, ops, nops) = (
        sc.take(8 * ml * rows)?,
        sc.take(8 * ml * rows)?,
        sc.take(4 * rows)?,
    );
    let mut a = [
        Arg::P(counts),
        u(chunks),
        u(rows),
        u(ml),
        Arg::P(kept),
        Arg::P(leaf),
        Arg::P(nleaf),
        Arg::P(ops),
        Arg::P(nops),
    ];
    dev.runc("ot_plan", rows, &mut a)?;
    let below = sc.take(4 * rows * len)?;
    let mut a = [
        Arg::P(bd),
        ll,
        Arg::P(thr),
        Arg::P(code),
        Arg::P(counts),
        u(chunks),
        Arg::P(below),
    ];
    dev.c.run("ot_scatter", grid, 256, &mut a)?;
    let sums = sc.take(4 * ml * rows)?;
    let mut a = [
        Arg::P(below),
        ll,
        Arg::P(leaf),
        Arg::P(nleaf),
        Arg::P(nzv),
        u(ml),
        u(rows),
        Arg::P(sums),
    ];
    dev.runc("ot_leaf", ml * rows, &mut a)?;
    let mut a = [
        Arg::P(sums),
        Arg::P(ops),
        Arg::P(nops),
        Arg::P(nzv),
        Arg::P(kept),
        Arg::P(code),
        u(ml),
        u(rows),
        Arg::P(fill),
    ];
    dev.runc("ot_fill", rows, &mut a)?;
    let mut a = [Arg::P(code), u(b), u(c), Arg::P(dev.status)];
    dev.runc("ot_status", b, &mut a)
}
