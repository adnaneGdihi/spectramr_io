//! A key written with its non-finite check: a plain stack is scanned while it is copied, any
//! other plan is counted before it is written. The bytes written are `column::write`'s.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::kernels::math::finite::scan_of;
use super::super::kernels::math::stack::{stack_observed, stack_threads};
use super::column::write;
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
        if let Some((dt, value)) = self.check {
            if col.is_stack() && !stack_scanned(dt, items, dst, t)? {
                return Ok(());
            }
            // The owner's counts and message; a stack reaches this only to raise.
            check_finite(self.key, self.plan, items, dt, value, t)?;
        }
        write(col, items, shapes, size, fill, dst, t)
    }
}

/// `stack_threads(items, dst)` that also answers whether any item holds an inf or NaN of `dt`.
pub fn stack_scanned(
    dt: DType,
    items: &[&[u8]],
    dst: &mut [u8],
    threads: usize,
) -> Result<bool, Error> {
    let Some(scan) = scan_of(dt) else {
        return stack_threads(items, dst, threads).map(|()| false);
    };
    let special = AtomicBool::new(false);
    stack_observed(items, dst, threads, |piece| {
        if scan(piece) {
            special.store(true, Ordering::Relaxed);
        }
    })?;
    Ok(special.into_inner())
}
