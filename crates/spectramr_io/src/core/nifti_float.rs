//! The float outputs of a NIfTI read, `dtype="float32"` and `dtype="float64"`: nibabel's
//! `get_fdata(dtype=...)`. A scaled value is `x * slope + inter` in float64 (two separately rounded
//! operations, each skipped when it is the identity, so a `-0.0` product keeps its sign when
//! `inter` is 0), then cast to the output type; an unscaled one is cast directly. Checked bitwise
//! against nibabel 5.4.2 on numpy 2.5.2 (`tests/test_nifti_dtype.py`).
//! A complex image refuses: nibabel drops the imaginary part with a warning.

use super::cast_kernel::cast_bytes;
use super::dtype::{DType, cast_mut};
use super::error::{Error, Result};

/// What the caller asked the voxels to be returned as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Want {
    /// The stored dtype, or float32 (float64 for complex) when the header scales it.
    #[default]
    Native,
    F32,
    F64,
}

impl Want {
    pub fn parse(name: Option<&str>) -> Result<Self> {
        match name {
            None => Ok(Want::Native),
            Some("float32") => Ok(Want::F32),
            Some("float64") => Ok(Want::F64),
            Some(other) => Err(Error::Value(format!(
                "dtype must be None, \"float32\" or \"float64\"; got {other:?}"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Want::Native => "None",
            Want::F32 => "float32",
            Want::F64 => "float64",
        }
    }

    /// The returned dtype: the requested float, else float32 when the header scales (complex128
    /// for complex, nibabel's dtype), else the stored one.
    pub fn output(self, stored: DType, scaled: bool) -> DType {
        match (self, scaled, stored.is_complex()) {
            (Want::F32, ..) => DType::F32,
            (Want::F64, ..) => DType::F64,
            (Want::Native, false, _) => stored,
            (Want::Native, true, true) => DType::C128,
            (Want::Native, true, false) => DType::F32,
        }
    }
}

/// nibabel's `apply_read_scaling` skips `* 1` and `+ 0`; `+ -0.0` is the exact no-op.
fn operands(scaling: Option<(f64, f64)>) -> Option<(f64, f64)> {
    scaling.map(|(slope, inter)| match (slope == 1.0, inter == 0.0) {
        (true, _) => (1.0, inter),
        (_, true) => (slope, -0.0),
        _ => (slope, inter),
    })
}

/// `out` (`n` elements of `want`) from the stored values in `src`.
pub fn convert(
    dt: DType,
    src: &[u8],
    swap: bool,
    scaling: Option<(f64, f64)>,
    want: Want,
    n: usize,
    out: &mut [u8],
) -> Result<()> {
    let aff = operands(scaling);
    let unsupported = || Error::Value(format!("internal: no float conversion of {dt:?}"));
    match want {
        Want::F32 => {
            let dst = cast_mut::<f32>(out, n)?;
            super::super::by_src!(dt, S => {
                cast_bytes::<S, f32>(src, swap, dst, (0, 0), aff);
                Ok(())
            }, _ => Err(unsupported()))
        }
        Want::F64 => {
            let dst = cast_mut::<f64>(out, n)?;
            super::super::by_src!(dt, S => {
                cast_bytes::<S, f64>(src, swap, dst, (0, 0), aff);
                Ok(())
            }, _ => Err(unsupported()))
        }
        Want::Native => Err(unsupported()),
    }
}

#[cfg(test)]
#[path = "nifti_float_tests.rs"]
mod tests;
