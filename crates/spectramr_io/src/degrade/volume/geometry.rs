//! `degradations/geometry.py::AcquisitionGeometry`: how a 5-D `(B, C, D, H, W)` input was
//! acquired (D the slice index or kz, H the phase-encode axis, W the readout), with the owner's
//! validation and refusal texts. A volume call without a geometry is refused (`resolve_geometry`).

use super::super::super::core::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Multislice2d,
    Volume3d,
}

impl Mode {
    pub const NAMES: [(&'static str, Mode); 2] = [
        ("multislice_2d", Mode::Multislice2d),
        ("volume_3d", Mode::Volume3d),
    ];

    pub fn name(self) -> &'static str {
        Self::NAMES
            .iter()
            .find(|(_, m)| *m == self)
            .map_or("", |(n, _)| n)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceOrder {
    Sequential,
    Interleaved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineOrder {
    Linear,
    Centric,
    KzInner,
    KyInner,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub mode: Mode,
    /// `(slice or kz, pe, ro)` in mm; `None` is unknown.
    pub voxel_mm: Option<[f64; 3]>,
    pub slice_thickness_mm: Option<f64>,
    pub slice_gap_mm: f64,
    pub slice_order: SliceOrder,
    pub line_order: LineOrder,
    /// The image axis along B0: 0 slice, 1 phase encode, 2 readout.
    pub b0_axis: usize,
}

/// The geometry as the binding reads it from a dict, every field optional but `mode`.
#[derive(Clone, Debug, Default)]
pub struct Fields {
    pub mode: Option<String>,
    pub voxel_mm: Option<Vec<f64>>,
    pub slice_thickness_mm: Option<f64>,
    pub slice_gap_mm: Option<f64>,
    pub slice_order: Option<String>,
    pub line_order: Option<String>,
    pub b0_axis: Option<String>,
}

fn one_of<T: Copy>(what: &str, got: &str, names: &[(&str, T)]) -> Result<T> {
    names
        .iter()
        .find(|(n, _)| *n == got)
        .map(|(_, v)| *v)
        .ok_or_else(|| {
            let mut legal: Vec<&str> = names.iter().map(|(n, _)| *n).collect();
            legal.sort_unstable();
            Error::Value(format!("{what} must be one of {legal:?}, got {got:?}"))
        })
}

impl Geometry {
    /// Builds and validates (`AcquisitionGeometry.validate`); a 4-D slice mode is not a volume.
    pub fn from_fields(f: &Fields) -> Result<Self> {
        let mode = match f.mode.as_deref() {
            None => {
                return Err(Error::Value(
                    "5-D input needs an explicit AcquisitionMode".into(),
                ));
            }
            Some("slice_2d") => {
                return Err(Error::Value(
                    "5-D input (B, C, D, H, W) cannot carry acquisition mode slice_2d; declare \
                     multislice_2d or volume_3d"
                        .into(),
                ));
            }
            Some(m) => one_of("mode", m, &Mode::NAMES)?,
        };
        let slice_order = match f.slice_order.as_deref() {
            None => SliceOrder::Interleaved,
            Some(s) => one_of(
                "slice_order",
                s,
                &[
                    ("sequential", SliceOrder::Sequential),
                    ("interleaved", SliceOrder::Interleaved),
                ],
            )?,
        };
        let line_order = match f.line_order.as_deref() {
            None => LineOrder::Linear,
            Some(s) => one_of(
                "line_order",
                s,
                &[
                    ("linear", LineOrder::Linear),
                    ("centric", LineOrder::Centric),
                    ("kz_inner", LineOrder::KzInner),
                    ("ky_inner", LineOrder::KyInner),
                ],
            )?,
        };
        let b0_axis = match f.b0_axis.as_deref() {
            None | Some("slice") => 0,
            Some("pe") => 1,
            Some("ro") => 2,
            Some(b) => {
                return Err(Error::Value(format!(
                    "b0_axis must be one of ['pe', 'ro', 'slice'], got {b:?}"
                )));
            }
        };
        let voxel_mm = match &f.voxel_mm {
            None => None,
            Some(v) => match v.as_slice() {
                [a, b, c] if v.iter().all(|s| *s > 0.0) => Some([*a, *b, *c]),
                _ => {
                    return Err(Error::Value(format!(
                        "voxel_mm must be a 3-tuple of positive floats, got {v:?}"
                    )));
                }
            },
        };
        let gap = f.slice_gap_mm.unwrap_or(0.0);
        if gap < 0.0 || gap.is_nan() {
            return Err(Error::Value(format!(
                "slice_gap_mm must be >= 0, got {gap}"
            )));
        }
        if let Some(t) = f.slice_thickness_mm
            && (t.is_nan() || t <= 0.0)
        {
            return Err(Error::Value(format!(
                "slice_thickness_mm must be > 0, got {t}"
            )));
        }
        if mode != Mode::Multislice2d && (f.slice_thickness_mm.is_some() || gap != 0.0) {
            return Err(Error::Value(format!(
                "slice_thickness_mm / slice_gap_mm describe a multislice stack; they cannot be \
                 set in mode {}",
                mode.name()
            )));
        }
        if let (Some(v), Some(t)) = (voxel_mm, f.slice_thickness_mm)
            && v[0] < t + gap
        {
            return Err(Error::Value(format!(
                "slice spacing voxel_mm[0]={} is smaller than slice_thickness_mm={t} + \
                 slice_gap_mm={gap}; voxel_mm is ordered (slice, pe, ro)",
                v[0]
            )));
        }
        Ok(Self {
            mode,
            voxel_mm,
            slice_thickness_mm: f.slice_thickness_mm,
            slice_gap_mm: gap,
            slice_order,
            line_order,
            b0_axis,
        })
    }

    /// `thickness_over_pitch`: the slice thickness in pitches, 1 for contiguous slices.
    pub fn thickness_over_pitch(&self, name: &str) -> Result<f64> {
        match (self.slice_thickness_mm, self.voxel_mm) {
            (None, _) => Ok(1.0),
            (Some(_), None) => Err(Error::Value(format!(
                "{name}: slice_thickness_mm needs voxel_mm to give the slice pitch"
            ))),
            (Some(t), Some(v)) => Ok(t / v[0]),
        }
    }

    /// `through_slice_factor`'s thickness over pitch for a stack of `d` slices: 1 without `voxel_mm`,
    /// where [`Self::thickness_over_pitch`] refuses; `None` where no factor applies (a volume, one
    /// slice).
    pub fn through_slice_ratio(&self, d: usize) -> Option<f32> {
        let through = self.mode == Mode::Multislice2d && d > 1;
        through.then(|| match (self.slice_thickness_mm, self.voxel_mm) {
            (Some(t), Some(v)) => (t / v[0]) as f32,
            _ => 1.0,
        })
    }

    /// `thickness_mm`: the thickness, or the pitch for contiguous slices.
    pub fn thickness_mm(&self, name: &str) -> Result<f64> {
        let v = self.voxel_mm.ok_or_else(|| {
            Error::Value(format!(
                "{name}: this needs voxel_mm (mm quantities along the slice axis)"
            ))
        })?;
        Ok(self
            .slice_thickness_mm
            .filter(|t| *t != 0.0)
            .unwrap_or(v[0]))
    }
}
