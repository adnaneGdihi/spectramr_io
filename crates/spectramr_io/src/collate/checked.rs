//! A key written with its non-finite check: a plain stack is scanned while it is copied, any
//! other plan is counted before it is written. The bytes written are `column::write`'s.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::kernels::math::stack::{copy_streamed, stack_pieces, stack_threads};
use super::column::write;
use super::finite::Scan;
use super::image::{KeyPlan, check_finite};
use std::sync::atomic::{AtomicBool, Ordering};

/// One key's write: `check` is its dtype and the fill value when the owner validates it.
pub struct Checked<'a> {
    pub key: &'a str,
    pub plan: &'a KeyPlan,
    pub check: Option<(DType, f64)>,
    pub threads: usize,
}

impl Checked<'_> {
    /// Fill `dst` from `items`, or raise the owner's refusal when a checked key holds an inf or
    /// NaN. A stack that raises has already been copied into `dst`.
    pub fn write(
        &self,
        items: &[&[u8]],
        shapes: &[&[usize]],
        size: usize,
        fill: &[u8],
        dst: &mut [u8],
    ) -> Result<(), Error> {
        let KeyPlan::Tensor { col, .. } = self.plan else {
            return Ok(());
        };
        let t = self.threads;
        let finite = || match self.check {
            Some((dt, value)) => check_finite(self.key, self.plan, items, dt, value, t),
            None => Ok(()),
        };
        match self.check {
            Some((dt, _)) if col.is_stack() => match stack_scanned(dt, items, dst, t)? {
                Some(true) => finite(), // the owner's counts and message
                _ => Ok(()),
            },
            _ => {
                finite()?;
                write(col, items, shapes, size, fill, dst, t)
            }
        }
    }
}

/// The bytes of an item scanned and copied as one piece: small enough that the copy reads the
/// piece the scan just loaded from the core's own cache (256 KiB L2 on the cluster CPUs).
const PIECE: usize = 64 << 10;

/// From this item size on the pieces are written with non-temporal stores, as the one `memcpy`
/// of the plain stack writes an item this large.
const STREAM_MIN: usize = 4 << 20;

/// `stack_threads(items, dst)` that also answers whether any item holds an inf or NaN of `dt`
/// (`None`: `dt` has none, a plain stack). Each piece is scanned just before it is copied, so
/// the check adds no second pass over memory; the bytes written are the plain stack's.
pub fn stack_scanned(
    dt: DType,
    items: &[&[u8]],
    dst: &mut [u8],
    threads: usize,
) -> Result<Option<bool>, Error> {
    let Some(scan) = Scan::of(dt) else {
        return stack_threads(items, dst, threads).map(|()| None);
    };
    let streamed = items.first().is_some_and(|it| it.len() >= STREAM_MIN);
    let special = AtomicBool::new(false);
    stack_pieces(items, dst, threads, PIECE, |src, out| {
        if scan.any(src) {
            special.store(true, Ordering::Relaxed);
        }
        if streamed {
            copy_streamed(src, out);
        } else {
            out.copy_from_slice(src);
        }
    })?;
    Ok(Some(special.into_inner()))
}
