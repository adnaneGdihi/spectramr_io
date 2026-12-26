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

use super::bruker_geometry;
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
    let v = visu.floats(key)?.ok_or_else(|| missing(key))?;
    if v.len() != 1 && v.len() != frames {
        return Err(Error::Value(format!(
            "visu_pars: ##${key} has {} values for {frames} frames",
            v.len()
        )));
    }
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

    /// `(name, length)` of each frame group, fastest first.
    fn groups(&self) -> Result<Attr> {
        let mut out = Vec::new();
        let mut n = 1usize;
        for g in self.visu.structs("VisuFGOrderDesc")?.unwrap_or_default() {
            let len = g.first().and_then(|n| n.parse::<usize>().ok());
            let (Some(len), Some(name)) = (len, g.get(1)) else {
                return Err(Error::Value(format!("VisuFGOrderDesc record {g:?}")));
            };
            n = n.saturating_mul(len);
            let name = Attr::from(name.as_str());
            out.push(Attr::Tuple(vec![name, Attr::Int(len as i64)]));
        }
        if !out.is_empty() && n != self.frames() {
            return Err(Error::Value(format!(
                "the frame groups of visu_pars hold {n} frames, VisuCoreFrameCount is {}",
                self.frames()
            )));
        }
        Ok(Attr::Tuple(out))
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
        let scale = |v: &[f64]| {
            let one = v.len() == 1;
            Attr::Tuple(
                frame
                    .indices()
                    .map(|f| Attr::Float(v[if one { 0 } else { f }]))
                    .collect(),
            )
        };
        let text =
            |k: &str| -> Result<Attr> { Ok(self.visu.string(k)?.map_or(Attr::None, Attr::Str)) };
        let floats = |k: &str| -> Result<Attr> {
            Ok(self.visu.floats(k)?.map_or(Attr::None, |v| {
                Attr::Tuple(v.into_iter().map(Attr::Float).collect())
            }))
        };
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
            ("frame_groups".into(), self.groups()?),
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
        out.extend(bruker_geometry::attrs(&self.visu, size, self.frames())?);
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
        let inner = 2.min(self.shape.len() - 1);
        let bytes = self.shape[..inner].iter().product::<usize>() * self.dtype.size();
        let per_frame: usize = self.shape[inner..self.shape.len() - 1].iter().product();
        let at = |v: &[f64], p: usize| v[if v.len() == 1 { 0 } else { p / per_frame }];
        planes.read(
            &self.dims,
            self.values,
            |p| p as u64 * bytes as u64,
            |p| (at(&self.slope, p), at(&self.offset, p)),
            out,
        )
    }
}
