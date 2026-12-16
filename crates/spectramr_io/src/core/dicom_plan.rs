//! What a DICOM read selects and returns: the volume in slice-normal order
//! (`dicom_geometry.rs`), basic indexing over it, and the parallel decode into one buffer.
//!
//! Peak memory: output + per thread one file's pixel samples (+ one decoded frame when the
//! selection is a part of each frame). A multi-frame file holds its samples once, shared by the
//! threads. The PixelData element is moved out of the parsed object, not copied. Picked slices
//! decode on scoped threads (`scoped_par`, fork-safe, `RAYON_NUM_THREADS` sized); each writes
//! its own slab, so the bytes do not depend on the thread count. The sample loop masks bits per
//! element and has no SIMD variant.
//!
//! Cost: `plan` opens and parses every file of a series once, up to PixelData, whatever the
//! selection. `fill` reads each picked file's PixelData with one `pread` at the offset that pass
//! found, or parses the file again when PixelData is not its last element (`dicom_pixel_at.rs`).
//!
//! Equivalence: the standard (PS3.3 C.7.6.2, C.7.6.3, C.7.6.16, C.11.1.1.2), checked per voxel
//! against each source file's own IPP and pixels (native/tests/test_dicom_geometry.py,
//! test_dicom_standard.py): pixels bitwise, affine to 1e-6 mm. Differences from the retiring
//! pydicom reader (`readers/dicom.py`), each pinned by a test in those files or in
//! test_dicom_errors.py / test_dicom_scaling.py:
//! - slices are ordered by IPP along row x col, not by InstanceNumber; InstanceNumber is needed
//!   only without positions, and a duplicate is then no error
//!   (`test_order_differs_from_the_library_reader`,
//!   `test_duplicate_instance_number_is_no_error_when_positions_order`);
//! - the slice spacing is the mean IPP gap along the normal, required uniform, not the distance
//!   between the first two files (`test_inconsistent_series_raise_naming_the_value`);
//! - several volumes in one folder or one Enhanced file (multi-echo, multi-b DWI, fMRI: slices
//!   sharing a position) raise; so does a folder of multi-frame files
//!   (`coincident`, `test_a_folder_of_multiframe_files_raises`);
//! - the affine describes the on-disk volume, not the first picked file
//!   (`test_selection_does_not_move_the_affine`);
//! - a legacy multi-frame file (no functional groups) has no per-frame position, so no affine
//!   (`test_legacy_multiframe_has_no_per_frame_position`); PixelSpacing without position still
//!   gives the in-plane spacing (`test_pixel_spacing_without_position_keeps_the_in_plane_spacing`);
//! - Enhanced MR is rescaled and positioned from its functional groups, and its frames are
//!   ordered along the normal (`test_enhanced_mr_per_frame_rescale`);
//! - without a float option the output is float64 when any slice of the volume is rescaled,
//!   not only a picked one (`test_dtype_follows_the_volume_not_the_selection`);
//! - a lone RescaleSlope or RescaleIntercept is applied with the other at its identity, where
//!   `apply_rescale` needs both (`test_dicom_golden.py::test_lone_rescale_tag_is_applied_and_reported`,
//!   `test_dicom_scaling.py::test_lone_rescale_tag_differs_from_the_library_reader`);
//! - attrs add `frame: "LPS"`, `photometric` and the MR acquisition parameters
//!   (`test_mr_acquisition_attrs`); an absent or wrong HighBit, mosaics, palette images and
//!   mixed series raise;
//! - compressed transfer syntaxes raise naming the UID (`test_compressed_syntax_raises_naming_the_uid`).
//!
//! The float option (`Float`) returns what the retired `DicomStrategy` pydicom path returned,
//! bitwise (frozen in native/tests/goldens/dicom_strategy.npz): every sample as float32 or
//! float64, rescaled where a tag is present; float32 as NumPy computes it, `f32(x) * f32(slope)`
//! then `+ f32(inter)`, each rounded. The output is the caller's float, so the route casts
//! nothing.

use super::dicom::{Error, Header, Kind, Samples, pixel_samples, read_header, series_headers};
use super::dicom_geometry::{Slice, Spacing, volume};
use super::dicom_pixels::{Sample, decode};
use super::dicom_source::Source;
use super::dtype::DType;
use super::dtype::cast_mut;
use super::geometry::Affine;
use super::names::{List, Names};
use super::reader::{Attrs, Layout, Order, Reader};
use super::scoped_par;
use super::select::{Ax, Dim, Form, Selector, gather, resolve};
use std::path::Path;
use std::sync::Arc;

type Res<T> = Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutKind {
    Raw(Kind),
    F32,
    F64,
}

/// The float a caller asks every sample in: `F32` / `F64` decode straight into it, rescaled or
/// not. Without one, the samples are raw unless some slice is rescaled, then float64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Float {
    F32,
    F64,
}

impl Float {
    /// `"float32"` or `"float64"`; anything else raises.
    pub fn parse(name: &str) -> Res<Float> {
        const NAMES: Names<Float> = Names::pairs(
            &[("float32", Float::F32), ("float64", Float::F64)],
            "float_dtype is 'float32' or 'float64'; got {name:?}",
            List::Brackets,
        );
        Ok(NAMES.parse(name)?)
    }
}

pub struct Plan {
    pub files: Arc<Vec<Header>>,
    pub picked: Vec<Slice>,
    pub rest: Vec<Dim>,
    pub out_shape: Vec<usize>,
    pub out: OutKind,
    pub affine: Option<Affine>,
    pub spacing: Option<Spacing>,
    pub shape_on_disk: Vec<usize>,
    /// The first picked slice, else the volume's first: the source of per-slice attrs.
    pub reference: Slice,
    /// Whether the slices' RescaleSlope / RescaleIntercept are applied; false keeps stored samples.
    pub rescale: bool,
}

fn not_bare(sel: &Selector) -> Res<()> {
    if sel.form == Form::Bare {
        return Err(Error::Type(format!(
            "a DICOM selector is a tuple of ints and slices; got {}",
            sel.repr
        )));
    }
    Ok(())
}

fn no_ellipsis(index: &[Ax]) -> Res<()> {
    if index.iter().any(|a| matches!(a, Ax::Ellipsis)) {
        return Err(Error::Value(
            "a DICOM series selector indexes (slice, row, col) explicitly; no Ellipsis".into(),
        ));
    }
    Ok(())
}

/// Read headers, order the volume, pick slices, and fix the output shape and dtype. `force`
/// frames a file as `dicom_bytes.rs` does; a series directory refuses it.
pub fn plan(src: &Source, index: &[Ax], float: Option<Float>, force: bool) -> Res<Plan> {
    plan_with(src, index, float, force, true)
}

/// [`plan`] with the rescale optional: `rescale = false` leaves every sample as stored.
pub fn plan_with(
    src: &Source,
    index: &[Ax],
    float: Option<Float>,
    force: bool,
    rescale: bool,
) -> Res<Plan> {
    src.refuse_series(force)?;
    let (files, series) = match src.series_dir() {
        Some(dir) => {
            no_ellipsis(index)?;
            (series_headers(dir)?, true)
        }
        None => (Arc::new(vec![read_header(src, force)?]), false),
    };
    plan_files(files, src.label(), series, index, float, rescale)
}

/// [`plan`] over headers already read: `path` only names the source in messages.
pub fn plan_files(
    files: Arc<Vec<Header>>,
    path: &Path,
    series: bool,
    index: &[Ax],
    float: Option<Float>,
    rescale: bool,
) -> Res<Plan> {
    let vol = volume(&files, series)?;
    let (rows, cols, n) = (files[0].rows, files[0].cols, vol.slices.len());
    let (lead, rest, on_disk) = if series {
        let k = index.len().min(1);
        let lead = resolve(&index[..k], &[n])?.remove(0);
        (
            lead,
            resolve(&index[k..], &[rows, cols])?,
            vec![n, rows, cols],
        )
    } else if files[0].frames > 1 {
        let mut dims = resolve(index, &[n, rows, cols])?;
        (dims.remove(0), dims, vec![n, rows, cols])
    } else {
        let one = Dim {
            keep: false,
            ..Dim::full(1)
        };
        (one, resolve(index, &[rows, cols])?, vec![rows, cols])
    };
    let picked: Vec<Slice> = lead.indices().map(|i| vol.slices[i]).collect();
    if series && picked.is_empty() {
        return Err(Error::Value(format!(
            "{}: the selector picks no slice",
            path.display()
        )));
    }
    let mut out_shape = if lead.keep {
        vec![picked.len()]
    } else {
        vec![]
    };
    out_shape.extend(rest.iter().filter(|d| d.keep).map(|d| d.count));
    let out = match float {
        Some(Float::F32) => OutKind::F32,
        Some(Float::F64) => OutKind::F64,
        None if rescale && vol.slices.iter().any(|s| s.plane.rescale.is_some()) => OutKind::F64,
        None => OutKind::Raw(files[0].kind()),
    };
    Ok(Plan {
        reference: picked.first().copied().unwrap_or(vol.slices[0]),
        files,
        picked,
        rest,
        out_shape,
        out,
        affine: vol.affine,
        spacing: vol.spacing,
        shape_on_disk: on_disk,
        rescale,
    })
}

/// Decode every picked slice into its slab of `out` on scoped threads (fork-safe); errors name
/// the file. A single file's samples are read once and shared by the threads.
pub fn fill<T: Sample>(plan: &Plan, out: &mut [T]) -> Res<()> {
    let slab: usize = plan.rest.iter().map(|d| d.count).product();
    let h0 = &plan.files[0];
    let frame_shape = [h0.rows, h0.cols];
    // Identity on both axes, not just full length: a reversed slice must go through `gather`.
    let whole = plan.rest.iter().zip(frame_shape).all(|(d, n)| d.is_full(n));
    let one = |h: &Header, s: &Slice, samples: &Samples, dst: &mut [T]| -> Res<()> {
        let src = samples.frame(h, s.frame)?;
        let resc = s.plane.rescale.filter(|_| plan.rescale);
        if whole {
            decode(h, src, resc, dst);
        } else {
            let mut full = vec![T::default(); h.rows * h.cols];
            decode(h, src, resc, &mut full);
            gather(&full, &frame_shape, &plan.rest, dst);
        }
        Ok(())
    };
    if plan.files.len() == 1 {
        if plan.picked.is_empty() {
            return Ok(());
        }
        let samples = pixel_samples(h0)?.for_header(h0);
        return scoped_par::try_for_each_slab(out, slab, &plan.picked, |s, dst| {
            one(h0, s, &samples, dst)
        });
    }
    scoped_par::try_for_each_slab(out, slab, &plan.picked, |s, dst| {
        let h = &plan.files[s.file];
        one(h, s, &pixel_samples(h)?.for_header(h), dst)
    })
}

impl Plan {
    /// [`Reader::open`] of a path or an in-memory file (`dicom_source.rs`), with every sample in
    /// `float` when given; `force` relaxes the framing (`dicom_bytes.rs`).
    pub fn open_source(
        src: &Source,
        sel: &Selector,
        float: Option<Float>,
        force: bool,
    ) -> Res<Self> {
        Self::open_source_with(src, sel, float, force, true)
    }

    /// [`Plan::open_source`] with `rescale = false` returning the stored samples.
    pub fn open_source_with(
        src: &Source,
        sel: &Selector,
        float: Option<Float>,
        force: bool,
        rescale: bool,
    ) -> Res<Self> {
        not_bare(sel)?;
        plan_with(src, &sel.items, float, force, rescale)
    }
}

/// A DICOM file or a series directory as one array in slice-normal order, rescaled to float64
/// when any slice is, indexed by ints and slices.
impl Reader for Plan {
    const FORMAT: &'static str = "dicom";

    fn open(path: &Path, sel: &Selector) -> Res<Self> {
        Plan::open_source(&Source::file(path), sel, None, false)
    }

    fn layout(&self) -> Layout {
        let dtype = match self.out {
            OutKind::F32 => DType::F32,
            OutKind::F64 => DType::F64,
            OutKind::Raw(Kind(1, false)) => DType::U8,
            OutKind::Raw(Kind(1, true)) => DType::I8,
            OutKind::Raw(Kind(2, false)) => DType::U16,
            OutKind::Raw(Kind(2, true)) => DType::I16,
            OutKind::Raw(Kind(_, false)) => DType::U32,
            OutKind::Raw(Kind(_, true)) => DType::I32,
        };
        Layout {
            dtype,
            shape: self.out_shape.clone(),
            order: Order::C,
        }
    }

    fn attrs(&self) -> Res<Attrs> {
        Ok(super::dicom_attrs::attrs(self))
    }

    fn read_into(self, out: &mut [u8]) -> Res<()> {
        let n = self.out_shape.iter().product();
        match self.layout().dtype {
            DType::F32 => fill(&self, cast_mut::<f32>(out, n)?),
            DType::F64 => fill(&self, cast_mut::<f64>(out, n)?),
            DType::U8 => fill(&self, cast_mut::<u8>(out, n)?),
            DType::I8 => fill(&self, cast_mut::<i8>(out, n)?),
            DType::U16 => fill(&self, cast_mut::<u16>(out, n)?),
            DType::I16 => fill(&self, cast_mut::<i16>(out, n)?),
            DType::U32 => fill(&self, cast_mut::<u32>(out, n)?),
            _ => fill(&self, cast_mut::<i32>(out, n)?),
        }
    }
}

#[cfg(test)]
#[path = "dicom_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "dicom_bound_tests.rs"]
mod bound_tests;
