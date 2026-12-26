//! The parallel decode of a [`Plan`]'s picked slices into one buffer (`dicom_plan.rs`).

use super::dicom::{Error, Header, Samples, pixel_samples};
use super::dicom_geometry::Slice;
use super::dicom_pixel_at::with_frame;
use super::dicom_pixels::{Frame, Sample, decode};
use super::dicom_plan::Plan;
use super::scoped_par;
use super::select::gather;
use std::sync::Arc;

type Res<T> = Result<T, Error>;

/// Decode every picked slice into its slab of `out` on scoped threads (fork-safe); errors name
/// the file. A single file's samples are read once and shared by the threads, or only the picked
/// frames when they are fewer than all.
pub fn fill<T: Sample>(plan: &Plan, out: &mut [T]) -> Res<()> {
    let slab: usize = plan.rest.iter().map(|d| d.count).product();
    let h0 = &plan.files[0];
    let frame_shape = [h0.rows, h0.cols];
    // Identity on both axes, not just full length: a reversed slice must go through `gather`.
    let whole = plan.rest.iter().zip(frame_shape).all(|(d, n)| d.is_full(n));
    let put = |h: &Header, s: &Slice, src: Frame<'_>, dst: &mut [T]| {
        let resc = s.plane.rescale.filter(|_| plan.rescale);
        if whole {
            decode(h, src, resc, dst);
        } else {
            let mut full = vec![T::default(); h.rows * h.cols];
            decode(h, src, resc, &mut full);
            gather(&full, &frame_shape, &plan.rest, dst);
        }
    };
    let one = |h: &Header, s: &Slice, samples: &Samples, dst: &mut [T]| -> Res<()> {
        samples.with(h, s.frame, |f| put(h, s, f, dst))
    };
    if plan.files.len() == 1 {
        if plan.picked.is_empty() {
            return Ok(());
        }
        if let Some(at) = h0
            .pixel_at
            .filter(|_| h0.tiles == 0 && plan.picked.len() < h0.frames)
        {
            let src = h0.src.open()?;
            return scoped_par::try_for_each_slab(out, slab, &plan.picked, |s, dst| {
                with_frame(&src, h0, at, s.frame, |f| put(h0, s, f, dst))
            });
        }
        let samples = match &plan.samples {
            Some(s) => s.clone(),
            None => Arc::new(pixel_samples(h0)?),
        };
        return scoped_par::try_for_each_slab(out, slab, &plan.picked, |s, dst| {
            one(h0, s, &samples, dst)
        });
    }
    scoped_par::try_for_each_slab(out, slab, &plan.picked, |s, dst| {
        let h = &plan.files[s.file];
        one(h, s, &pixel_samples(h)?, dst)
    })
}
