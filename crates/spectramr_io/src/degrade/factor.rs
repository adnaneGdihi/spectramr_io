//! A k-space window op apart from the device that runs it ([`Window`]): the factor is the one
//! owner of what the op computes, the host (`run_window`) and the CUDA stage (`cuda::ops`) each
//! apply it.

use super::super::core::error::Result;
use super::kspace::{Mul, Per, through_kspace_unless_one};
use super::{Applied, C32, Ctx};

/// What a window op does, apart from the device that runs it: return before any transform, or
/// one real factor per `Per` through k-space (`fft2c`, multiply, `ifft2c`).
pub(crate) enum Window {
    Skip(Applied),
    Mul(Vec<f32>, Per),
}

impl Window {
    /// Every factor is exactly one, so `buf` stays as it is (`through_kspace_unless_one`).
    #[cfg(feature = "cuda")]
    pub(crate) fn all_one(&self) -> bool {
        matches!(self, Window::Mul(m, _) if m.iter().all(|&v| v == 1.0))
    }
}

/// `w` on `buf` on the host.
pub(crate) fn run_window(ctx: &Ctx, buf: &mut [C32], w: Window) -> Result<Applied> {
    match w {
        Window::Skip(a) => Ok(a),
        Window::Mul(m, per) => through_kspace_unless_one(ctx, buf, Mul::Real(&m), per),
    }
}
