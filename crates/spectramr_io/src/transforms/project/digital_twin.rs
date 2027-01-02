//! `DigitalTwinDegradation` (`data/transforms/tio_physics.py`, `apply_transform`): the file's k-space
//! ([`acquired_source`]; Re/Im-interleaved float32 coils) goes `ifft2c`, one planned twin
//! call ([`degrade::apply_plan`], each depth slice an independent 2-D slice), `fft2c`, and becomes
//! `input`; `target` is a copy of the k-space when absent. A stamped `acquired_extent` that is a
//! padded slice runs the twin at its native size and pads the output with zeros
//! (`TwinProvider._run`); a crop or a window raises, and so does an undersampling twin on a padded
//! slice (`digital_twin/provider.py`, `regions.py`).
//!
//! Equivalence: the twin's, per stage (`degrade/twin.rs`), plus one `FFT_RTOL` for the k-space round
//! trip, which the stages of one plan do not share. The plan holds the levels of the owner's twin
//! (`twin_plan.py`), size-independent: the profile's dwell is read at the call's readout length.
//! Draws: the master seed is a Philox stream keyed `(run_seed, file_id, slice)` (off the
//! counter); equal in distribution only, the owner's replays as `DigitalTwinDegradation.master_seed`
//! (any int width). Built by `degrade_spec`. Refused by name: markers, coil maps, `multislice_2d`
//! (shell). Peak memory: the canonical complex copy, the twin's gathers and the output.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::degrade::{self, Draws, TwinPlan};
use super::super::super::kernels::fft::{Dir, fft2c};
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::layout::{channel_stacked_array, join_pairs, plane_after};
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::{Stage, StageCtx};
use super::acquired_source::{Source, acquired_source};
use super::degrade_layout::Layout;
use num_complex::Complex;

type C32 = Complex<f32>;

/// The stream salt of the master seed.
pub(crate) const MASTER: &str = "digital_twin_degradation|master";
/// The history tag, the shell's class name.
pub const TAG: &str = "DigitalTwinDegradation";
pub(crate) const EXTENT: &str = "acquired_extent";

pub struct DigitalTwin {
    /// `True` for TorchIO `W` (PE on the canonical PE axis), `False` for `H`.
    pub pe_w: bool,
    pub plan: TwinPlan,
    pub run_seed: Option<i64>,
}

/// The acquisition's `(offset, size)` in the canonical `(PE, RO)` plane; `None` unstamped.
fn region(s: &Subject<'_>, pe_w: bool) -> Result<Option<([i64; 2], [i64; 2])>> {
    let Some((stamp, _)) = s.array(EXTENT) else {
        return Ok(None);
    };
    extent_region(stamp.view::<i64>()?, pe_w).map(Some)
}

/// The `(offset, size)` in the canonical `(PE, RO)` plane of a stamped `(ox, oy, oz, nx, ny, nz)`.
pub(crate) fn extent_region(v: &[i64], pe_w: bool) -> Result<([i64; 2], [i64; 2])> {
    if v.len() != 6 {
        return Err(Error::Value(format!(
            "'{EXTENT}' must hold (ox, oy, oz, nx, ny, nz); got {} values",
            v.len()
        )));
    }
    let (pe, ro) = if pe_w { (0, 1) } else { (1, 0) };
    Ok(([v[pe], v[ro]], [v[3 + pe], v[3 + ro]]))
}

/// The native `(offset, size)` of a padded slice, `None` for a whole input; a crop raises.
fn padded(
    r: Option<([i64; 2], [i64; 2])>,
    input: [usize; 2],
) -> Result<Option<([usize; 2], [usize; 2])>> {
    let Some((o, n)) = r else { return Ok(None) };
    let inside = (0..2).all(|i| o[i] >= 0 && n[i] > 0 && o[i] + n[i] <= input[i] as i64);
    if !inside {
        return Err(Error::Value(format!(
            "the twin got a crop or a window of an acquisition: a {input:?} input holds part of a \
             {n:?} acquisition at offset {o:?}. The twin runs on whole acquisitions only; set \
             data.sampling.patch_size to at least the slice, and crop after the twin."
        )));
    }
    let (o, n) = (
        [o[0] as usize, o[1] as usize],
        [n[0] as usize, n[1] as usize],
    );
    Ok((o != [0, 0] || n != input).then_some((o, n)))
}

/// `rows` planes of the `input` grid cut to the region `(o, n)` (`cut`), or planes of the region
/// placed back into zeros of the `input` grid (`unpad`, `pad_to`).
fn window<T: Copy + Default>(
    src: &[T],
    rows: usize,
    input: [usize; 2],
    (o, n): ([usize; 2], [usize; 2]),
    cut: bool,
) -> Vec<T> {
    let mut out = vec![
        T::default();
        rows * if cut {
            n[0] * n[1]
        } else {
            input[0] * input[1]
        }
    ];
    for r in 0..rows {
        for i in 0..n[0] {
            let big = (r * input[0] + o[0] + i) * input[1] + o[1];
            let small = (r * n[0] + i) * n[1];
            if cut {
                out[small..small + n[1]].copy_from_slice(&src[big..big + n[1]]);
            } else {
                out[big..big + n[1]].copy_from_slice(&src[small..small + n[1]]);
            }
        }
    }
    out
}

impl DigitalTwin {
    /// The native window of a padded slice (`None`: the whole input), refusing a crop and an
    /// undersampling twin on a padded slice.
    pub(crate) fn window(
        &self,
        r: Option<([i64; 2], [i64; 2])>,
        input: [usize; 2],
    ) -> Result<Option<([usize; 2], [usize; 2])>> {
        let pad = padded(r, input)?;
        if pad.is_some() && self.plan.stages.iter().any(|(n, _)| n == "undersampling") {
            let [pe_len, ro_len] = input;
            return Err(Error::Value(format!(
                "the twin undersamples k-space on the native grid, which is not the k-space of the \
                 padded {pe_len}x{ro_len} input; serve slices of at least data.sampling.patch_size \
                 for an undersampling twin"
            )));
        }
        Ok(pad)
    }

    fn master(&self, s: &Subject<'_>, ctx: &mut StageCtx) -> Result<i128> {
        if let Some(m) = ctx.replayed_as::<i128>(TAG, "master_seed", 0)? {
            return Ok(m);
        }
        ctx.open(TAG)?;
        master_of(&StageCtx::per_sample_stream(
            s,
            MASTER,
            self.run_seed,
            None,
        )?)
    }
}

/// The k-space the twin corrupts, by the keys the item holds.
pub(crate) fn source(has: impl Fn(&str) -> bool) -> Result<Source> {
    acquired_source(TAG, has)?.ok_or_else(|| {
        Error::Value(
            "DigitalTwinDegradation found no acquisition to corrupt: it reads 'kspace_raw' or \
             'kspace'. Serve a dataset that emits k-space, or turn \
             physics.digital_twin.apply_as_transform off."
                .into(),
        )
    })
}

/// The twin's master seed from the sample's keyed stream (salt [`MASTER`]).
pub(crate) fn master_of(stream: &Stream) -> Result<i128> {
    let mut m = [0u64; 1];
    stream.fill_below((1u64 << 31) - 1, 0, &mut m)?;
    Ok(i128::from(m[0]))
}

impl Stage for DigitalTwin {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let source = source(|k| s.contains(k))?;
        let makes_target = source.makes_target(TAG)?;
        let src = s.image(source.key)?;
        let x = src.data();
        let sh = x.shape().to_vec();
        if sh.len() != 4 || x.dtype() != DType::F32 || !sh[0].is_multiple_of(2) {
            return Err(Error::Value(format!(
                "DigitalTwinDegradation expects float32 Re/Im coils (C, W, H, D) with even C; got \
                 {} of shape {sh:?}",
                x.dtype().name()
            )));
        }
        let dims = [sh[0] / 2, sh[1], sh[2], sh[3]];
        let [coils, w, h, d] = dims;
        let (pe_len, ro_len) = if self.pe_w { (w, h) } else { (h, w) };
        let mut z = vec![C32::default(); x.len() / 2];
        join_pairs(x.view::<f32>()?, plane_after(&sh, 0), &mut z, |v| v);
        let layout = Layout {
            pe_w: self.pe_w,
            volume: false,
        };
        let mut k = layout.there(&z, &dims, ctx.threads)?;
        let master = self.master(s, ctx)?;
        let pad = self.window(region(s, self.pe_w)?, [pe_len, ro_len])?;
        let t = ctx.threads;
        fft2c(&mut k, (pe_len, ro_len, 1), Dir::Inverse, t)?;
        let rows = d * coils;
        let input = [pe_len, ro_len];
        let win = pad.unwrap_or(([0, 0], input));
        let img = if pad.is_some() {
            window(&k, rows, input, win, true)
        } else {
            k
        };
        let mut out = vec![C32::default(); img.len()];
        let shape = [d, coils, win.1[0], win.1[1]];
        let no_draws = Draws::new(Vec::new());
        degrade::apply_plan(
            shape,
            &self.plan,
            Some(master),
            t,
            &img,
            &mut out,
            &no_draws,
        )?;
        let mut k = if pad.is_some() {
            window(&out, rows, input, win, false)
        } else {
            out
        };
        fft2c(&mut k, (pe_len, ro_len, 1), Dir::Forward, t)?;
        let mut ri = channel_stacked_array(&layout.back(&k, &dims, t)?, &dims)?;
        ri.canonical_nan();
        if ri.shape() != sh.as_slice() {
            return Err(Error::Value(format!(
                "DigitalTwinDegradation must preserve shape: in {sh:?}, out {:?}.",
                ri.shape()
            )));
        }
        let affine = *src.affine();
        let target = makes_target.then(|| x.clone().into_owned());
        let new = |a: Array<'static>| Image::new(a, Some(affine), Kind::Scalar, Domain::Image);
        s.insert("input".into(), Entry::Image(new(ri)?));
        if let Some(t) = target {
            s.insert("target".into(), Entry::Image(new(t)?));
        }
        Ok(())
    }
}
