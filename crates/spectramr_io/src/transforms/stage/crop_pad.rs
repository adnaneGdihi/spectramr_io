//! `Crop`, `Pad` and `CropOrPad` (`data/volumes/{crop_pad,crop_or_pad}.py`): every selected
//! image's voxels go through one byte gather (`transforms::spatial`) into a new buffer of its
//! dtype, and its affine origin moves by the cropped (or minus the padded) start. `CropOrPad`
//! places its target centred, or with crop starts drawn from `"CropOrPad"`'s stream, then runs
//! and records its `Pad` and `Crop` twins with the placement as 6-tuples. A mask-centred placement
//! is computed in Python and given as `fixed`. Peak memory: one output image at a time.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::crop_or_pad::{Plan, target_voxels};
use super::super::super::kernels::math::gather::gather_bytes;
use super::super::super::kernels::math::pad::PadMode;
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::geometry::shift;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::fill::fill_bytes;
use super::super::spatial::{crop, out_shape, pad};
use super::{Drawn, ItemDesc, Planned, Published, Select, Stage, StageCtx, Warning, put};

/// The flat `(w0, w1, h0, h1, d0, d1)` of per-axis `(start, end)` pairs.
pub type Six = [usize; 6];

pub fn six(p: [(usize, usize); 3]) -> Six {
    [p[0].0, p[0].1, p[1].0, p[1].1, p[2].0, p[2].1]
}

/// `x` through the byte gather `maps` (any dtype), `fill` where a map reads none.
pub fn gathered(
    x: &Array<'_>,
    maps: Vec<Vec<isize>>,
    fill: &[u8],
    t: usize,
) -> Result<Array<'static>> {
    let mut out = Array::zeros_of(x.dtype(), &out_shape(&maps))?;
    let (b, n, s) = (x.bytes(), x.itemsize(), x.shape());
    gather_bytes(b, n, s, &maps, fill, out.bytes_mut()?, t)?;
    Ok(out)
}

/// `x` without `bounds` voxels at the start and end of each spatial axis.
pub fn cropped(x: &Array<'_>, bounds: Six, t: usize) -> Result<Array<'static>> {
    let s = x.shape();
    let mut fin = [0usize; 3];
    for a in 0..3 {
        fin[a] = s[a + 1]
            .checked_sub(bounds[2 * a + 1])
            .ok_or_else(|| Error::Value(format!("crop {bounds:?} exceeds shape {s:?}")))?;
    }
    let maps = crop(s, [bounds[0], bounds[2], bounds[4]], fin)?;
    gathered(x, maps, &vec![0; x.itemsize()], t)
}

/// `x` padded by `bounds` with `mode` (`value` is a constant mode's fill).
pub fn padded(
    x: &Array<'_>,
    bounds: Six,
    mode: PadMode,
    value: f64,
    t: usize,
) -> Result<Array<'static>> {
    let maps = pad(x.shape(), bounds, mode)?;
    let fill = fill_bytes(x.dtype(), x.itemsize(), mode, value, x.bytes())?;
    gathered(x, maps, &fill, t)
}

/// `CropOrPad`'s placement: centred, or with crop starts drawn from `stream` (axis `a` reads
/// draw `a`, uniform below the axis's crop total plus one).
#[allow(clippy::too_many_arguments)]
pub fn placement(
    src: [usize; 3],
    target: [Option<f64>; 3],
    units: &str,
    spacing: [f64; 3],
    only_crop: bool,
    only_pad: bool,
    stream: Option<&Stream>,
) -> Result<Plan> {
    let target = target_voxels(target, units, spacing, src)?;
    let plan = Plan::centred(src, target, only_crop, only_pad)?;
    let (Some(stream), Some(c)) = (stream, plan.cropping) else {
        return Ok(plan);
    };
    let mut start = [0usize; 3];
    for (a, (b, e)) in c.iter().enumerate() {
        let mut s = [0u64; 1];
        stream.fill_below((b + e + 1) as u64, a as u64, &mut s)?;
        start[a] = s[0] as usize;
    }
    plan.with_crop_start(start)
}

/// `CropOrPad`'s refusal of a subject whose images disagree in affine or shape.
pub const NOT_ONE_SPACE: &str = "As described above, some images in the subject are not in the \
     same space. You probably can use the transforms ToCanonical and Resample to fix this.";

pub struct Crop {
    pub bounds: Six,
    pub select: Select,
}

/// The affines of the images `select` keeps, their origins moved by each of `starts` in turn.
fn shifted(select: &Select, item: &ItemDesc<'_>, starts: &[[i64; 3]]) -> Published {
    let moved = |i: super::ImageDesc<'_>| {
        let affine = starts.iter().fold(*i.affine, |a, s| shift(&a, *s));
        (i.name.to_owned(), affine)
    };
    Published {
        affines: (item.selected(select, false).into_iter())
            .map(moved)
            .collect(),
        entries: Vec::new(),
    }
}

/// The start of `b` along each axis, `sign` its direction.
fn start(b: Six, sign: i64) -> [i64; 3] {
    [b[0], b[2], b[4]].map(|v| sign * v as i64)
}

impl Stage for Crop {
    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        Ok(shifted(&self.select, item, &[start(self.bounds, 1)]))
    }

    fn once(&self, _: &ItemDesc<'_>, twins: &[String]) -> Option<String> {
        self.select.once(twins)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, false) {
            let image = s.image(&name)?;
            let out = cropped(image.data(), self.bounds, ctx.threads)?;
            let a = shift(image.affine(), start(self.bounds, 1));
            put(s, &name, out)?;
            s.image_mut(&name)?.set_affine(a);
        }
        Ok(())
    }
}

/// A padding mode as given: a name, a number (a constant fill) or a callable (refused).
#[derive(Clone, Debug)]
pub enum PadSpec {
    Named(String),
    Number(f64),
    Callable,
}

impl PadSpec {
    /// The mode and its fill (`plane::mode_of`): the name `"constant"` fills numpy's 0.
    pub fn resolve(&self) -> Result<(PadMode, f64)> {
        match self {
            PadSpec::Named(n) => Ok((PadMode::parse(n)?, 0.0)),
            PadSpec::Number(v) => Ok((PadMode::Constant, *v)),
            PadSpec::Callable => Err(Error::Unsupported(
                "a callable padding mode runs Python per call; it is not implemented natively"
                    .into(),
            )),
        }
    }
}

pub struct Pad {
    pub bounds: Six,
    pub mode: PadSpec,
    pub select: Select,
}

impl Stage for Pad {
    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        Ok(shifted(&self.select, item, &[start(self.bounds, -1)]))
    }

    fn once(&self, _: &ItemDesc<'_>, twins: &[String]) -> Option<String> {
        self.select.once(twins)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, false) {
            let image = s.image(&name)?;
            let dt = image.data().dtype().name();
            let statistic = match &self.mode {
                PadSpec::Named(m) if m == "mean" || m == "median" => Some(m),
                _ => None,
            };
            if let Some(m) = statistic.filter(|_| !dt.starts_with("float") && dt != "bfloat16") {
                ctx.warnings.push(Warning {
                    message: format!(
                        "The constant value computed for padding mode \"{m}\" might be \
                         truncated  in the output, as the data type of the input image is not \
                         float. Consider converting the image to a floating point type before \
                         applying this transform."
                    ),
                });
            }
            let (mode, value) = self.mode.resolve()?;
            let out = padded(image.data(), self.bounds, mode, value, ctx.threads)?;
            let a = shift(image.affine(), start(self.bounds, -1));
            put(s, &name, out)?;
            s.image_mut(&name)?.set_affine(a);
        }
        Ok(())
    }
}

pub struct CropOrPad {
    pub target: [Option<f64>; 3],
    pub units: String,
    pub only_crop: bool,
    pub only_pad: bool,
    pub random: bool,
    pub pad: Pad,
    /// A placement Python computed (`mask_name`): `(padding, cropping)`.
    pub fixed: Option<(Option<Six>, Option<Six>)>,
    pub record: bool,
}

fn as_tuple(b: Six) -> Meta {
    Meta::Tuple(b.iter().map(|&v| Meta::Int(v as i64)).collect())
}

impl CropOrPad {
    /// Whether a placement reads the item's stream.
    fn draws(&self) -> bool {
        self.random && self.fixed.is_none()
    }

    fn plan(
        &self,
        src: [usize; 3],
        spacing: [f64; 3],
        stream: Option<&Stream>,
    ) -> Result<(Option<Six>, Option<Six>)> {
        if let Some(f) = self.fixed {
            return Ok(f);
        }
        let (o, p) = (self.only_crop, self.only_pad);
        let plan = placement(src, self.target, &self.units, spacing, o, p, stream)?;
        Ok((plan.padding.map(six), plan.cropping.map(six)))
    }

    /// The selected images' affines after the placement `stream` gives.
    fn moved(&self, item: &ItemDesc<'_>, stream: Option<&Stream>) -> Result<Published> {
        let Some(first) = item.0.first() else {
            return Ok(Published::default());
        };
        let (padding, cropping) = self.plan(first.size(), first.spacing(), stream)?;
        let pad = padding.filter(|_| !self.only_crop).map(|b| start(b, -1));
        let crop = cropping.filter(|_| !self.only_pad).map(|b| start(b, 1));
        let starts: Vec<_> = pad.into_iter().chain(crop).collect();
        Ok(shifted(&self.pad.select, item, &starts))
    }
}

impl Stage for CropOrPad {
    fn planned(&self) -> Planned {
        if self.draws() {
            Planned::Draws
        } else {
            Planned::Batch
        }
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        let stream = ctx.stream("CropOrPad")?;
        Ok(Drawn::Placed(
            stream.seed(),
            self.moved(item, Some(&stream))?,
        ))
    }

    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        if self.draws() {
            return Ok(Published::default());
        }
        self.moved(item, None)
    }

    fn once(&self, _: &ItemDesc<'_>, twins: &[String]) -> Option<String> {
        self.pad.select.once(twins)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if s.check_consistent_affine().and(s.spatial_shape()).is_err() {
            return Err(Error::Runtime(NOT_ONE_SPACE.into()));
        }
        let stream = if self.draws() {
            Some(ctx.stream("CropOrPad")?)
        } else {
            None
        };
        let (padding, cropping) = self.plan(s.spatial_shape()?, s.spacing()?, stream.as_ref())?;
        if let Some(b) = padding.filter(|_| !self.only_crop) {
            let (mode, select) = (self.pad.mode.clone(), self.pad.select.clone());
            Pad {
                bounds: b,
                mode,
                select,
            }
            .apply(s, ctx)?;
            if self.record {
                s.add_stage("Pad", vec![("padding".into(), as_tuple(b))]);
            }
        }
        if let Some(b) = cropping.filter(|_| !self.only_pad) {
            let select = self.pad.select.clone();
            Crop { bounds: b, select }.apply(s, ctx)?;
            if self.record {
                s.add_stage("Crop", vec![("cropping".into(), as_tuple(b))]);
            }
        }
        Ok(())
    }
}
