//! `Flip` / `RandomFlip` on the device: one gather per element (`gm_flip`), the cost of the copy
//! the host makes (`stage/flip.rs flipped`), so the result is bitwise the host's. `RandomFlip`
//! draws its axes from the item's stream key as the host does (`u < flip_probability` per axis
//! among `axes`); an item with no axis drawn is copied.

use super::common::{aligned, built, u};
use super::{BLOCK, Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::rng::Stream;
use crate::transforms::stage::flip::{Flip, RandomFlip};

/// Each item's axis bit set.
fn flags(call: &Call) -> Result<Vec<u32>> {
    (0..call.shape[0])
        .map(|k| {
            let axes = if call.name == "Flip" {
                built::<Flip>(call, k)?.axes
            } else {
                let o = built::<RandomFlip>(call, k)?;
                let seed = call.seeds.and_then(|s| s.get(k)).ok_or_else(|| {
                    Error::Value("RandomFlip on the device needs each item's stream key".into())
                })?;
                let mut un = [0f64; 3];
                Stream::from_owner_seed(*seed).fill_uniform_f64(0, &mut un)?;
                (0..3)
                    .filter(|&i| o.flip_probability > un[i] && o.axes.contains(&i))
                    .collect()
            };
            axes.iter().try_fold(0u32, |f, &a| {
                if a > 2 {
                    Err(Error::Value(format!("flip axis {a} must be 0, 1 or 2")))
                } else {
                    Ok(f | 1 << a)
                }
            })
        })
        .collect()
}

pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    Ok(aligned(4 * call.shape[0]))
}

pub(super) fn flip(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let f = flags(call)?;
    let t = dev.table(0, &f)?;
    gather(dev, call, (x, out), t)
}

/// `gm_flip` over every channel volume with the per-item flags at `t`.
fn gather(dev: &Dev, call: &Call, (x, out): (u64, u64), t: u64) -> Result<()> {
    let [_, c, nx, ny, nz] = call.shape;
    let _ = grid(call)?;
    let mut a = [Arg::P(x), Arg::P(out), Arg::P(t), u(c), u(nx), u(ny), u(nz)];
    let [b, _, nx, ny, nz] = call.shape;
    let rows = u32::try_from(b * c * nx)
        .ok()
        .filter(|&r| r < 65536)
        .ok_or_else(|| {
            Error::Unsupported(format!("{} planes exceed one flip launch", b * c * nx))
        })?;
    let blocks = ((ny * nz).div_ceil(1024)) as u32;
    dev.c.run("gm_flip", (blocks, rows), BLOCK, &mut a)
}

/// The (voxel blocks, items * channels) grid of one channel volume per row.
pub(super) fn grid(call: &Call) -> Result<(u32, u32)> {
    let [b, c, nx, ny, nz] = call.shape;
    let vox = nx * ny * nz;
    let fits = u32::try_from(vox).is_ok() && u32::try_from(b * c).is_ok_and(|r| r < 65536);
    if !fits {
        return Err(Error::Unsupported(format!(
            "{vox} voxels by {} channel rows exceed one gather launch",
            b * c
        )));
    }
    Ok(((vox as u32).div_ceil(BLOCK), (b * c) as u32))
}

/// The voxel-identity stages (`_NoOpTransform`, `_SyncSubjectAttributes`, `StampAcquiredExtent`,
/// `EnsureSpatialConsistency`): they change subject metadata only, so the device batch is copied
/// through `gm_flip` with no axis set.
pub(super) fn identity(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let t = dev.table(0, &vec![0u32; call.shape[0]])?;
    let [_, c, nx, ny, nz] = call.shape;
    let n = dev.elems();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(t),
        u(c),
        u(nx),
        u(ny),
        u(nz),
        Arg::L(n as u64),
    ];
    dev.runc("gm_flip", n, &mut a)
}
