//! Plans: one rustfft planner per precision on each *calling* thread, so a length is planned
//! once per Python thread and process and then reused; the workers of a call share the planned
//! `Arc<dyn Fft>`. A thread-local holds no lock, so a forked child cannot inherit a held one.
//! rustfft picks AVX, SSE or scalar code at run time on its own (`FftPlanner::new`).

use rustfft::{Fft, FftDirection, FftNum, FftPlanner};
use std::cell::RefCell;
use std::sync::Arc;

/// The two precisions the kernels run in (complex64 and complex128).
pub trait FftReal: FftNum {
    fn of(x: f64) -> Self;
    fn plan(n: usize, dir: FftDirection) -> Arc<dyn Fft<Self>>;
}

thread_local! {
    static P32: RefCell<FftPlanner<f32>> = RefCell::new(FftPlanner::new());
    static P64: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

fn cached<T: FftNum>(
    cell: &RefCell<FftPlanner<T>>,
    n: usize,
    dir: FftDirection,
) -> Arc<dyn Fft<T>> {
    match cell.try_borrow_mut() {
        Ok(mut p) => p.plan_fft(n, dir),
        // Unreachable today (no re-entry); a fresh planner keeps it panic-free if that changes.
        Err(_) => FftPlanner::new().plan_fft(n, dir),
    }
}

impl FftReal for f32 {
    fn of(x: f64) -> Self {
        x as f32
    }
    fn plan(n: usize, dir: FftDirection) -> Arc<dyn Fft<Self>> {
        P32.with(|c| cached(c, n, dir))
    }
}

impl FftReal for f64 {
    fn of(x: f64) -> Self {
        x
    }
    fn plan(n: usize, dir: FftDirection) -> Arc<dyn Fft<Self>> {
        P64.with(|c| cached(c, n, dir))
    }
}
