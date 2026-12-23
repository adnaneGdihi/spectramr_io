//! The normal operator of a segmented off-resonance forward on CUDA, by one Toeplitz kernel for
//! each pair of segments: pad with the phases, cuFFT, the pairwise products, cuFFT, crop.

use super::super::{CudaSpace, DevVector, same, u};
use super::NONCART;
use crate::backend::cuda::nufft::{self, Arg, fft};
use crate::core::error::{Error, Result};
use crate::kernels::nufft::toeplitz_tiles::pair_list;
use crate::solvers::noncart::{Keys, MOST, Ops, Segmented, Spec};
use crate::solvers::space::C32;

/// The device's `CpuSegments`.
pub struct CudaSegments {
    image: (usize, usize),
    segments: usize,
    pairs: usize,
    coils: usize,
    /// Coil planes of a block, and the most of them that go through the grids at once.
    planes: usize,
    batch: usize,
    /// The key of each block.
    kernel: Vec<usize>,
    /// `(keys, pairs, 2h, 2w)`.
    khat: u64,
    /// `(items, frames, l, h, w)`.
    phase: u64,
    /// `(batch, l, 2h, 2w)`.
    grid: u64,
}

/// The grids of one pass of `Ops::segmented`: 128 MB at 256 x 256, whatever the batch.
const GRIDS: usize = 64;

impl CudaSpace {
    pub(super) fn pair_kernels(
        &self,
        spec: &Spec<Self>,
        by: &Segmented,
        keys: Keys,
    ) -> Result<CudaSegments> {
        let (m, l, planes, (h, w)) = (spec.m, by.l, keys.planes, spec.geo.image);
        if l > MOST {
            return Err(Error::Value(format!("{l} segments, more than {MOST}")));
        }
        let list = pair_list(l);
        let host = |v: &[C32]| -> Result<u64> {
            let mut to = DevVector::at(self.take(size_of_val(v))?, v.len());
            self.load(v, &mut to)?;
            Ok(to.ptr)
        };
        let (b, pair) = (host(by.b)?, self.take(8 * m)?);
        let of: Vec<_> = keys.of.iter().map(|&(t, w, _)| (t, w)).collect();
        let khat = self.khats(spec, &of, list.len(), |k, i| {
            let row = |q: usize| Arg::P(b + (8 * (keys.of[k].2 * l + q) * m) as u64);
            let mut a = [
                row(list[i].0),
                row(list[i].1),
                Arg::P(pair),
                Arg::L(m as u64),
            ];
            self.run_in(&NONCART, "nc_pair", (m, 1), &mut a)?;
            Ok(pair)
        })?;
        let batch = (GRIDS / l).clamp(1, planes);
        self.fft_room(&[2 * h, 2 * w], batch * l)?;
        self.fft_room(&[2 * h, 2 * w], (planes % batch).max(1) * l)?;
        Ok(CudaSegments {
            image: (h, w),
            segments: l,
            pairs: list.len(),
            coils: spec.coils,
            planes,
            batch,
            kernel: keys.kernel,
            khat,
            phase: host(by.phase)?,
            grid: self.take(32 * batch * l * h * w)?,
        })
    }

    pub(super) fn by_pairs(
        &self,
        t: &mut CudaSegments,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let Some(launch) = &self.l else {
            return Ok(());
        };
        same("coil data", x.len, out.len)?;
        let nl = nufft::launch(self.ordinal, launch.stream())?;
        let ((h, w), l) = (t.image, t.segments);
        let (cells, hw) = (4 * h * w, h * w);
        for first in (0..t.kernel.len() * t.planes).step_by(t.planes) {
            let khat = t.khat + (8 * t.kernel[first / t.planes] * t.pairs * cells) as u64;
            for from in (0..t.planes).step_by(t.batch) {
                let (n, p) = (t.batch.min(t.planes - from), first + from);
                let (g, both) = ((2 * h, 2 * w), n * l);
                // The phases are the image's, one for all of its coils.
                let image = |v: &DevVector| {
                    [
                        Arg::P(v.ptr + (8 * p * hw) as u64),
                        Arg::P(t.phase),
                        Arg::P(t.grid),
                        u(p),
                        u(t.coils),
                        u(l),
                        u(h),
                        u(w),
                        u(n),
                    ]
                };
                self.run_in(&NONCART, "nc_pad", (cells, both), &mut image(x))?;
                fft::fft_grids(
                    &nl,
                    self.ordinal,
                    t.grid,
                    g,
                    both,
                    self.library_work(),
                    false,
                )?;
                let mut a = [
                    Arg::P(khat),
                    Arg::P(t.grid),
                    Arg::L(cells as u64),
                    u(l),
                    u(n),
                ];
                self.run_in(&NONCART, "nc_mix", (cells, n), &mut a)?;
                fft::fft_grids(
                    &nl,
                    self.ordinal,
                    t.grid,
                    g,
                    both,
                    self.library_work(),
                    true,
                )?;
                self.run_in(&NONCART, "nc_crop", (hw, n), &mut image(out))?;
            }
        }
        Ok(())
    }
}
