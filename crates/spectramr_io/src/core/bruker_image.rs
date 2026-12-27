//! Bruker ParaVision reconstructed images (`pdata/<n>/2dseq` with its `visu_pars`) as a `Reader`:
//! `[x, y, frame]` or `[x, y, z, frame]` in Fortran order, first axis fastest, as the other volume
//! readers return theirs.
//!
//! `VisuCoreSize`, `VisuCoreFrameCount`, `VisuCoreWordType` and `VisuCoreByteOrder` give the
//! layout, and the file must have exactly that size. A value is `stored * VisuCoreDataSlope +
//! VisuCoreDataOffs` of its frame. Frames are in stored order; `attrs["frame_groups"]` lists what
//! they run over, fastest first (`("FG_ECHO", 3), ("FG_SLICE", 5)`), real and imaginary parts of
//! a complex reconstruction included (`FG_COMPLEX`).
//!
//! Refused: frames stored with two axes of different length exchanged (`VisuCoreTransposition`),
//! and a `2dseq` without `visu_pars` (before ParaVision 5). The parameters follow
//! brukerapi-python (MIT). Not verified on a scanner's own binary file.

use super::bruker_attrs::list;
use super::bruker_geometry::{self, Group, frame_groups};
use super::dtype::DType;
use super::error::{Error, Result};
use super::jcampdx::Params;
use super::plane_stack::{Planes, Values};
use super::reader::{Attr, Attrs, Layout, Order, Reader, shape_attr};
use super::select::{Dim, Selector, out_shape, resolve};
use super::staged;
use std::fs::File;
use std::path::Path;

pub struct Image {
    file: File,
    visu: Params,
    dtype: DType,
    big_endian: bool,
    /// The spatial (or spectral) axes, then the frames.
    shape: Vec<usize>,
    dims: Vec<Dim>,
    out: Vec<usize>,
    values: Values,
    slope: Vec<f64>,
    offset: Vec<f64>,
}

fn missing(key: &str) -> Error {
    Error::Value(format!("visu_pars has no ##${key}"))
}

/// One value per frame, a single value standing for all.
fn per_frame(visu: &Params, key: &str, frames: usize) -> Result<Vec<f64>> {
    let mut v = visu.floats(key)?.ok_or_else(|| missing(key))?;
    if v.len() != 1 && v.len() != frames {
        return Err(Error::Value(format!(
            "visu_pars: ##${key} has {} values for {frames} frames",
            v.len()
        )));
    }
    v.resize(frames, v[0]);
    Ok(v)
}

fn transposed(visu: &Params, size: &[usize]) -> Result<bool> {
    let Some(t) = visu.ints("VisuCoreTransposition")? else {
        return Ok(false);
    };
    let mut any = false;
    for &n in t.iter().filter(|&&n| n != 0) {
        any = true;
        // n exchanges axes n-1 and n; n = dimension count exchanges the first and the last.
        let n = usize::try_from(n).unwrap_or(usize::MAX);
        let (a, b) = if n >= size.len() {
            (0, size.len() - 1)
        } else {
            (n - 1, n)
        };
        if size[a] != size[b] {
            return Err(Error::Unsupported(format!(
                "2dseq frames of {size:?} stored with axes {a} and {b} exchanged \
                 (VisuCoreTransposition)"
            )));
        }
    }
    Ok(any)
}

impl Image {
    pub fn open_with(path: &Path, sel: &Selector, values: Values) -> Result<Self> {
        let dir = path.parent().unwrap_or(Path::new(""));
        let visu = Params::read(&dir.join("visu_pars"))?.ok_or_else(|| {
            Error::Unsupported("2dseq without its visu_pars (ParaVision before 5)".into())
        })?;
        let dtype = match visu.string("VisuCoreWordType")?.as_deref() {
            Some("_8BIT_UNSGN_INT") => DType::U8,
            Some("_16BIT_SGN_INT") => DType::I16,
            Some("_32BIT_SGN_INT") => DType::I32,
            Some("_32BIT_FLOAT") => DType::F32,
            Some(w) => return Err(Error::Unsupported(format!("VisuCoreWordType {w:?}"))),
            None => return Err(missing("VisuCoreWordType")),
        };
        let big_endian = match visu.string("VisuCoreByteOrder")?.as_deref() {
            Some("littleEndian") => false,
            Some("bigEndian") => true,
            // One byte has no order.
            None if dtype == DType::U8 => false,
            Some(b) => return Err(Error::Value(format!("VisuCoreByteOrder is {b:?}"))),
            None => return Err(missing("VisuCoreByteOrder")),
        };
        let mut shape = visu
            .ints("VisuCoreSize")?
            .ok_or_else(|| missing("VisuCoreSize"))?;
        if shape.is_empty() || shape.len() > 3 {
            return Err(Error::Unsupported(format!("2dseq frames of {shape:?}")));
        }
        shape.push(
            visu.int("VisuCoreFrameCount")?
                .ok_or_else(|| missing("VisuCoreFrameCount"))?,
        );
        let shape = shape
            .iter()
            .map(|&n| usize::try_from(n).ok().filter(|&n| n > 0))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::Value(format!("2dseq shape {shape:?} is not positive")))?;
        let file = staged::open(path)?;
        let len = file.metadata()?.len();
        let need = shape
            .iter()
            .try_fold(dtype.size() as u64, |n, &d| n.checked_mul(d as u64));
        if need != Some(len) {
            return Err(Error::Value(format!(
                "2dseq has {len} bytes, but visu_pars declares {shape:?} pixels of {}",
                dtype.name()
            )));
        }
        let frames = shape[shape.len() - 1];
        transposed(&visu, &shape[..shape.len() - 1])?;
        let dims = resolve(&sel.items, &shape)?;
        Ok(Image {
            slope: per_frame(&visu, "VisuCoreDataSlope", frames)?,
            offset: per_frame(&visu, "VisuCoreDataOffs", frames)?,
            out: out_shape(&dims),
            file,
            visu,
            dtype,
            big_endian,
            shape,
            dims,
            values,
        })
    }

    fn frames(&self) -> usize {
        self.shape[self.shape.len() - 1]
    }

    /// The frame groups, which must hold every frame.
    fn groups(&self) -> Result<Vec<Group>> {
        let groups = frame_groups(&self.visu)?;
        let n = groups.iter().fold(1usize, |n, g| n.saturating_mul(g.0));
        if !groups.is_empty() && n != self.frames() {
            return Err(Error::Value(format!(
                "the frame groups of visu_pars hold {n} frames, VisuCoreFrameCount is {}",
                self.frames()
            )));
        }
        Ok(groups)
    }
}

impl Reader for Image {
    const FORMAT: &'static str = "bruker_2dseq";
    const OVERWRITES: bool = true;

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        Self::open_with(path, sel, Values::F64)
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: self.values.dtype(self.dtype),
            shape: self.out.clone(),
            order: Order::F,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        let frame = &self.dims[self.dims.len() - 1];
        let scale = |v: &[f64]| Attr::Tuple(frame.indices().map(|f| v[f].into()).collect());
        let text = |k: &str| -> Result<Attr> { Ok(self.visu.string(k)?.into()) };
        let floats = |k: &str| -> Result<Attr> { Ok(list(self.visu.floats(k)?)) };
        let groups = self.groups()?;
        let named = |(n, name): &Group| Attr::Tuple(vec![name.as_str().into(), (*n as i64).into()]);
        let mut out: Attrs = vec![
            ("source_format".into(), "bruker_2dseq".into()),
            ("disk_dtype".into(), Attr::Dtype(self.dtype.name().into())),
            ("shape_on_disk".into(), shape_attr(&self.shape)),
            (
                "scaling_applied".into(),
                (self.values != Values::Stored).into(),
            ),
            ("scl_slopes".into(), scale(&self.slope)),
            ("scl_inters".into(), scale(&self.offset)),
            (
                "frame_groups".into(),
                Attr::Tuple(groups.iter().map(named).collect()),
            ),
            (
                "transposed".into(),
                transposed(&self.visu, &self.shape[..self.shape.len() - 1])?.into(),
            ),
            ("software_version".into(), text("VisuCreatorVersion")?),
            ("protocol_name".into(), text("VisuAcquisitionProtocol")?),
            ("sequence_name".into(), text("VisuAcqSequenceName")?),
            ("patient_position".into(), text("VisuSubjectPosition")?),
            ("echo_times_ms".into(), floats("VisuAcqEchoTime")?),
            (
                "repetition_time_ms".into(),
                floats("VisuAcqRepetitionTime")?,
            ),
            (
                "flip_deg".into(),
                Attr::from(self.visu.float("VisuAcqFlipAngle")?),
            ),
        ];
        let size = &self.shape[..self.shape.len() - 1];
        out.extend(bruker_geometry::attrs(
            &self.visu,
            size,
            &groups,
            self.frames(),
        )?);
        out.push(("protocol_text".into(), self.visu.text().into()));
        Ok(out)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let planes = Planes {
            file: &self.file,
            dtype: self.dtype,
            big_endian: self.big_endian,
            shape: &self.shape,
        };
        // A plane is two axes, so a 3-D frame has size[2] of them.
        let outer = planes.inner()..self.shape.len() - 1;
        let per_frame: usize = self.shape[outer].iter().product();
        planes.read(
            &self.dims,
            self.values,
            |p| p,
            |p| (self.slope[p / per_frame], self.offset[p / per_frame]),
            out,
        )
    }
}
