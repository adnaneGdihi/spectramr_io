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

    /// A real map broadcast to the call's `[B, C, H, W]` as torch broadcasts (rank <= 4, each
    /// dimension equal or 1, aligned right), in float32 as the owners' `.to(dtype)`.
    pub fn broadcast(&self, axis: &str, shape: [usize; 4]) -> Result<Vec<f32>> {
        let v = self.real()?;
        let r = self.shape.len();
        let fits = r <= 4
            && self
                .shape
                .iter()
                .zip(&shape[4 - r..])
                .all(|(&m, &n)| m == n || m == 1);
        if !fits {
            return Err(Error::Value(format!(
                "{axis}: {} of shape {:?} does not broadcast to the input {shape:?}",
                self.name, self.shape
            )));
        }
        let mut dims = [1usize; 4];
        dims[4 - r..].copy_from_slice(&self.shape);
        let full = c_strides(&dims);
        let stride: Vec<usize> = (0..4)
            .map(|d| if dims[d] == 1 { 0 } else { full[d] })
            .collect();
        let [b, c, h, w] = shape;
        let mut out = Vec::with_capacity(b * c * h * w);
        for i in 0..b {
            for j in 0..c {
                for y in 0..h {
                    let row = i * stride[0] + j * stride[1] + y * stride[2];
                    out.extend((0..w).map(|x| v[row + x * stride[3]] as f32));
                }
            }
        }
        Ok(out)
    }
}

/// The map input `name` broadcast to the call's `(B, C, H, W)` as `transmit_signal.lift_maps` then
/// torch do: rank 4 as the input, 5-D with a slice axis of 1, rank <= 3 against `(1, H, W)`.
pub(super) fn lifted_map(ctx: &Ctx, name: &str, axis: &str) -> Result<Option<Vec<f32>>> {
    let Some(a) = ctx.inputs.get(name) else {
        return Ok(None);
    };
    let mut view = a.clone();
    match a.shape.len() {
        5 if a.shape[2] == 1 => {
            view.shape.remove(2);
        }
        3 if a.shape[0] == 1 => {
            view.shape.remove(0);
        }
        4 | 2 | 1 | 0 => {}
        _ => {
            return Err(Error::Value(format!(
                "{axis}: {name} of shape {:?} does not broadcast to a one-slice volume {:?}",
                a.shape, ctx.shape
            )));
        }
    }
    view.broadcast(axis, ctx.shape).map(Some)
}

/// The call's `voxel_mm` `(slice, pe, ro)`: required, so a geometry's voxel size is never
/// silently taken as 1 mm; `None` is the owners' unknown voxel (`voxel_mm_or_unit`, unit sizes).
/// Three positive finite sizes or it raises, as `mm_to_px`.
pub(super) fn voxel_mm(ctx: &Ctx, axis: &str) -> Result<[f64; 3]> {
    Ok(voxel_mm_or_none(ctx, axis)?.unwrap_or([1.0; 3]))
}

/// [`voxel_mm`] keeping `None` apart, for an owner whose grid differs without a voxel size.
pub(super) fn voxel_mm_or_none(ctx: &Ctx, axis: &str) -> Result<Option<[f64; 3]>> {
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
