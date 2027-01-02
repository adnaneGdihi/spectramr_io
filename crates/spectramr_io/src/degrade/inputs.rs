//! Named auxiliary inputs of a degradation (`degrade_into(inputs=...)`): what an owner takes as a
//! kernel kwarg besides `x` and its options. The acquisition geometry's `voxel_mm`, a subject
//! image the transform reads through `input_keys` (`vessel_map`, `fat_map`, `qmaps.t1`/`t2`/`pd`)
//! and a caller's array (`coil_covariance`, `fat_fraction_map`, `kappa_map`) all arrive here,
//! one mechanism: an op declares the names it reads (`table::needs`) and any other name
//! raises. Values are kept in float64 (complex128 when complex), from which every owner's
//! `.to(dtype)` rounds exactly. Peak memory: the inputs once, in float64.

use super::super::core::error::{Error, Result};
use super::super::core::shape::c_strides;
use super::super::kernels::linalg::eigh::C64;
use super::Ctx;

/// An input's values.
#[derive(Clone, Debug)]
pub enum Values {
    Real(Vec<f64>),
    Complex(Vec<C64>),
    /// Python's `None`: the caller states the input is absent (shape `[]`).
    None,
}

#[derive(Clone, Debug)]
pub struct Input {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Values,
}

/// The inputs of one call.
#[derive(Clone, Debug, Default)]
pub struct Inputs(Vec<Input>);

impl Inputs {
    pub fn new(given: Vec<Input>) -> Result<Self> {
        for (i, a) in given.iter().enumerate() {
            let n: usize = a.shape.iter().product();
            let len = match &a.values {
                Values::Real(v) => v.len(),
                Values::Complex(v) => v.len(),
                Values::None => 1,
            };
            if n != len {
                return Err(Error::Value(format!(
                    "input {:?}: shape {:?} holds {n} values, got {len}",
                    a.name, a.shape
                )));
            }
            if given[..i].iter().any(|b| b.name == a.name) {
                return Err(Error::Value(format!("input {:?} given twice", a.name)));
            }
        }
        Ok(Self(given))
    }

    pub fn as_slice(&self) -> &[Input] {
        &self.0
    }

    /// Every given name is one the op declares.
    pub(super) fn check(&self, axis: &str, declared: &[&str]) -> Result<()> {
        match self.0.iter().find(|a| !declared.contains(&a.name.as_str())) {
            Some(a) => Err(Error::Type(format!(
                "{axis:?} takes no input {:?}; it reads {declared:?}",
                a.name
            ))),
            None => Ok(()),
        }
    }

    /// The input `name` unless absent or given as `None`.
    pub fn get(&self, name: &str) -> Option<&Input> {
        self.0
            .iter()
            .find(|a| a.name == name && !matches!(a.values, Values::None))
    }

    /// Whether `name` was passed at all (a `None` included).
    pub fn stated(&self, name: &str) -> bool {
        self.0.iter().any(|a| a.name == name)
    }
}

/// What sizing may read of an input: its name, shape and kind, never its values.
#[derive(Clone, Debug)]
pub struct InputShape {
    pub name: String,
    pub shape: Vec<usize>,
    /// `None`: stated absent.
    pub complex: Option<bool>,
}

/// The [`InputShape`] of each input of one call.
#[derive(Clone, Debug, Default)]
pub struct InputShapes(Vec<InputShape>);

impl InputShapes {
    pub fn new(given: Vec<InputShape>) -> Self {
        Self(given)
    }

    /// These shapes but for `name`.
    pub(crate) fn without(mut self, name: &str) -> Self {
        self.0.retain(|a| a.name != name);
        self
    }

    /// The input `name` unless absent or given as `None`.
    pub fn get(&self, name: &str) -> Option<&InputShape> {
        self.0
            .iter()
            .find(|a| a.name == name && a.complex.is_some())
    }
}

impl From<&Inputs> for InputShapes {
    fn from(inputs: &Inputs) -> Self {
        Self(
            inputs
                .0
                .iter()
                .map(|a| InputShape {
                    name: a.name.clone(),
                    shape: a.shape.clone(),
                    complex: match a.values {
                        Values::Real(_) => Some(false),
                        Values::Complex(_) => Some(true),
                        Values::None => None,
                    },
                })
                .collect(),
        )
    }
}

impl Input {
    pub fn real(&self) -> Result<&[f64]> {
        match &self.values {
            Values::Real(v) => Ok(v),
            _ => Err(Error::Type(format!("input {:?} must be real", self.name))),
        }
    }

    /// The values as complex (a real input has zero imaginary part).
    pub fn complex(&self) -> Vec<C64> {
        match &self.values {
            Values::Real(v) => v.iter().map(|&r| C64::new(r, 0.0)).collect(),
            Values::Complex(v) => v.clone(),
            Values::None => Vec::new(),
        }
    }

    /// A real map broadcast to `shape` (the call's `[B, C, H, W]` or `[B, C, D, H, W]`) as torch
    /// broadcasts (rank <= N, each dimension equal or 1, aligned right), in float32 as the
    /// owners' `.to(dtype)`.
    pub fn broadcast<const N: usize>(&self, axis: &str, shape: [usize; N]) -> Result<Vec<f32>> {
        self.broadcast_as(&self.shape, axis, shape)
    }

    /// [`Input::broadcast`] reading the values as shaped `dims` (as many values).
    pub(super) fn broadcast_as<const N: usize>(
        &self,
        dims: &[usize],
        axis: &str,
        shape: [usize; N],
    ) -> Result<Vec<f32>> {
        let v = self.real()?;
        let full = aligned(dims, shape).ok_or_else(|| {
            Error::Value(format!(
                "{axis}: {} of shape {:?} does not broadcast to the input {shape:?}",
                self.name, self.shape
            ))
        })?;
        let all = c_strides(&full);
        let stride = |d: usize| if full[d] == 1 { 0 } else { all[d] };
        let (w, step) = (shape[N - 1], stride(N - 1));
        let rows: usize = shape[..N - 1].iter().product();
        let mut out = Vec::with_capacity(rows * w);
        for r in 0..rows {
            let (mut rest, mut at) = (r, 0);
            for d in (0..N - 1).rev() {
                at += rest % shape[d] * stride(d);
                rest /= shape[d];
            }
            if step == 1 {
                out.extend(v[at..at + w].iter().map(|&v| v as f32));
            } else {
                out.extend(std::iter::repeat_n(v[at] as f32, w));
            }
        }
        Ok(out)
    }
}

/// `dims` aligned right to rank N (`1` in front) when each is equal to `shape`'s or 1.
pub(super) fn aligned<const N: usize>(dims: &[usize], shape: [usize; N]) -> Option<[usize; N]> {
    let r = dims.len();
    let fits = r <= N
        && dims
            .iter()
            .zip(&shape[N - r..])
            .all(|(&m, &n)| m == n || m == 1);
    fits.then(|| {
        let mut full = [1usize; N];
        full[N - r..].copy_from_slice(dims);
        full
    })
}

/// The map input `name` broadcast to the call's `(B, C, H, W)` as `transmit_signal.lift_maps` then
/// torch do: rank 4 as the input, 5-D with a slice axis of 1, rank <= 3 against `(1, H, W)`.
pub(crate) fn lifted_map(ctx: &Ctx, name: &str, axis: &str) -> Result<Option<Vec<f32>>> {
    lifted_map_to(ctx, name, axis, ctx.shape)
}

/// The rank-4 view `lift_maps` gives the map input `name` (`None` when absent).
pub(crate) fn lifted_dims(ctx: &Ctx, name: &str, axis: &str) -> Result<Option<[usize; 4]>> {
    let Some(a) = ctx.inputs.get(name) else {
        return Ok(None);
    };
    let mut dims = a.shape.clone();
    match a.shape.len() {
        5 if a.shape[2] == 1 => {
            dims.remove(2);
        }
        3 if a.shape[0] == 1 => {
            dims.remove(0);
        }
        4 | 2 | 1 | 0 => {}
        _ => {
            return Err(Error::Value(format!(
                "{axis}: {name} of shape {:?} does not broadcast to a one-slice volume {:?}",
                a.shape, ctx.shape
            )));
        }
    }
    aligned(&dims, ctx.shape).map(Some).ok_or_else(|| {
        Error::Value(format!(
            "{axis}: {name} of shape {dims:?} does not broadcast to the input {:?}",
            ctx.shape
        ))
    })
}

/// [`lifted_map`] broadcast to `shape` instead, a `(B or 1, C or 1, H, W)` the map's view
/// broadcasts to (the extents it does not vary along left at 1).
pub(crate) fn lifted_map_to(
    ctx: &Ctx,
    name: &str,
    axis: &str,
    shape: [usize; 4],
) -> Result<Option<Vec<f32>>> {
    let Some(dims) = lifted_dims(ctx, name, axis)? else {
        return Ok(None);
    };
    let a = ctx.inputs.get(name).expect("lifted_dims found it");
    a.broadcast_as(&dims, axis, shape).map(Some)
}

/// The call's `voxel_mm` `(slice, pe, ro)`: required, so a geometry's voxel size is never
/// silently taken as 1 mm; `None` is the owners' unknown voxel (`voxel_mm_or_unit`, unit sizes).
/// Three positive finite sizes or it raises, as `mm_to_px`.
pub(crate) fn voxel_mm(ctx: &Ctx, axis: &str) -> Result<[f64; 3]> {
    Ok(voxel_mm_or_none(ctx, axis)?.unwrap_or([1.0; 3]))
}

/// [`voxel_mm`] keeping `None` apart, for an owner whose grid differs without a voxel size.
pub(crate) fn voxel_mm_or_none(ctx: &Ctx, axis: &str) -> Result<Option<[f64; 3]>> {
    let Some(a) = ctx.inputs.get("voxel_mm") else {
        if ctx.inputs.stated("voxel_mm") {
            return Ok(None);
        }
        return Err(Error::Value(format!(
            "{axis} reads the acquisition geometry's voxel_mm: pass inputs={{'voxel_mm': \
             (slice, pe, ro) mm, or None when the geometry has none}}"
        )));
    };
    let v = a.real()?;
    match <[f64; 3]>::try_from(v) {
        Ok(s) if s.iter().all(|x| x.is_finite() && *x > 0.0) => Ok(Some(s)),
        _ => Err(Error::Value(format!(
            "voxel_mm must be three positive sizes (slice, pe, ro); got {v:?}"
        ))),
    }
}
