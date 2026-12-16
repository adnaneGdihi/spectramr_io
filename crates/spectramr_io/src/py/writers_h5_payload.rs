//! How one variable-length value of an array becomes the bytes the writer stores: a string as
//! its UTF-8 or ASCII bytes, a sequence as the bytes of a numpy array of its item type.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

pub(super) enum Conv<'py> {
    Str {
        utf8: bool,
    },
    /// A sequence of this numpy dtype.
    Seq(Bound<'py, PyAny>),
}

/// `a.tobytes()` of a C-contiguous array, copied once.
pub(super) fn bytes_of(a: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let b = a.call_method0("tobytes")?;
    Ok(b.cast::<PyBytes>()?.as_bytes().to_vec())
}

pub(super) fn payload(
    np: &Bound<'_, PyAny>,
    conv: &Conv<'_>,
    x: &Bound<'_, PyAny>,
) -> PyResult<Vec<u8>> {
    match conv {
        Conv::Str { utf8 } => {
            if let Ok(s) = x.cast::<PyString>() {
                if !utf8 && !s.to_str()?.is_ascii() {
                    return Err(PyValueError::new_err(
                        "an ASCII string holds non-ASCII text",
                    ));
                }
                return Ok(s.to_str()?.as_bytes().to_vec());
            }
            x.cast::<PyBytes>()
                .map(|b| b.as_bytes().to_vec())
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "a string value is str or bytes, not {}",
                        x.get_type()
                            .name()
                            .map_or_else(|_| "?".into(), |n| n.to_string())
                    ))
                })
        }
        Conv::Seq(dt) => {
            if let Ok(have) = x.getattr("dtype")
                && !have.eq(dt)?
            {
                return Err(PyValueError::new_err(format!(
                    "a variable-length value is {have}, its declared item type is {dt}"
                )));
            }
            let a = np.call_method1("ascontiguousarray", (x, dt))?;
            bytes_of(&a)
        }
    }
}
