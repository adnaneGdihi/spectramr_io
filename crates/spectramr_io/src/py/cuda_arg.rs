//! A CUDA tensor argument read through `__cuda_array_interface__`: its address and the bytes it
//! holds, after checking it is on the call's device, C-contiguous and of the declared dtype. The
//! bindings size every buffer from the tensor itself, so a short view of a larger cached block is
//! refused here rather than trusted on its address.

use super::super::core::dtype::DType;
use super::super::core::npy_writer::descr;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A checked tensor: its address and the bytes its view holds.
#[derive(Clone, Copy, Debug)]
pub(super) struct Buf {
    pub ptr: u64,
    pub bytes: usize,
}

fn itemsize(typestr: &str) -> PyResult<usize> {
    typestr[2..]
        .parse()
        .map_err(|_| PyValueError::new_err(format!("unreadable typestr {typestr:?}")))
}

/// The typestr of a dtype name (`"float32"` -> `"<f4"`): numpy's little-endian `descr`.
pub(super) fn typestr_of(dtype: &str) -> PyResult<String> {
    DType::from_name(dtype)
        .and_then(|d| descr(d, false).ok())
        .ok_or_else(|| PyValueError::new_err(format!("no typestr for dtype {dtype:?}")))
}

/// `t` on `device`, C-contiguous and, when `want` is given, of that typestr.
pub(super) fn buf(
    t: &Bound<'_, PyAny>,
    what: &str,
    device: i32,
    want: Option<&str>,
) -> PyResult<Buf> {
    let bad = |why: String| PyValueError::new_err(format!("{what}: {why}"));
    let dev: Option<i32> = t
        .getattr("device")
        .and_then(|d| d.getattr("index"))
        .and_then(|i| i.extract())
        .map_err(|_| bad("not a CUDA tensor".into()))?;
    if dev != Some(device) {
        return Err(bad(format!(
            "on device {dev:?}, the call runs on device {device}"
        )));
    }
    let cai = t
        .getattr("__cuda_array_interface__")
        .map_err(|e| bad(format!("no __cuda_array_interface__ ({e})")))?;
    let cai = cai
        .cast::<PyDict>()
        .map_err(|_| bad("unreadable array interface".into()))?;
    let get = |k: &str| {
        cai.get_item(k)
            .ok()
            .flatten()
            .ok_or_else(|| bad(format!("array interface has no {k:?}")))
    };
    let shape: Vec<usize> = get("shape")?.extract()?;
    let typestr: String = get("typestr")?.extract()?;
    let (ptr, _): (u64, bool) = get("data")?.extract()?;
    let size = itemsize(&typestr)?;
    if let Some(w) = want
        && w != typestr
    {
        return Err(bad(format!("dtype {typestr}, the call declares {w}")));
    }
    let strides: Option<Vec<isize>> = get("strides")?.extract()?;
    if let Some(s) = strides {
        let mut expect = size as isize;
        for (d, (&n, &st)) in shape.iter().zip(&s).enumerate().rev() {
            if n > 1 && st != expect {
                return Err(bad(format!(
                    "not contiguous (stride {st} bytes on dim {d}, contiguous is {expect}); \
                     pass tensor.contiguous()"
                )));
            }
            expect *= n as isize;
        }
    }
    let bytes = shape.iter().product::<usize>() * size;
    Ok(Buf { ptr, bytes })
}

/// `b` holds exactly `bytes` bytes.
pub(super) fn exact(b: Buf, bytes: usize, what: &str) -> PyResult<u64> {
    if b.bytes != bytes {
        return Err(PyValueError::new_err(format!(
            "{what}: the tensor holds {} bytes, the call needs {bytes}",
            b.bytes
        )));
    }
    Ok(b.ptr)
}

/// A `complex64` tensor on `device` holding exactly `bytes` bytes: its address.
pub(super) fn c64(t: &Bound<'_, PyAny>, what: &str, device: i32, bytes: usize) -> PyResult<u64> {
    exact(buf(t, what, device, Some("<c8"))?, bytes, what)
}

/// The `uint8` workspace tensor on `device`: its address and the bytes its view holds.
pub(super) fn workspace(t: &Bound<'_, PyAny>, device: i32) -> PyResult<(u64, usize)> {
    let b = buf(t, "workspace", device, Some("|u1"))?;
    Ok((b.ptr, b.bytes))
}

/// `b` holds at least `need` bytes.
pub(super) fn at_least(b: Buf, need: usize, what: &str) -> PyResult<u64> {
    if b.bytes < need {
        return Err(PyValueError::new_err(format!(
            "{what}: the tensor holds {} bytes, the call needs {need}",
            b.bytes
        )));
    }
    Ok(b.ptr)
}

/// The status record `(int32 [20] tensor, op id, call id)` of `gpu_status.reserve`, its tensor
/// checked like every other argument; `None` keeps no record.
pub(super) fn record_of(
    r: Option<(Bound<'_, PyAny>, i32, i32)>,
    device: i32,
) -> PyResult<(u64, i32, i32)> {
    use super::super::backend::cuda::status::RECORD_BYTES;
    let Some((t, op, call)) = r else {
        return Ok((0, 0, 0));
    };
    let b = buf(&t, "record", device, Some("<i4"))?;
    Ok((at_least(b, RECORD_BYTES, "record")?, op, call))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typestrs_are_the_little_endian_descrs() {
        for (dtype, typestr) in [
            ("float32", "<f4"),
            ("float64", "<f8"),
            ("complex64", "<c8"),
            ("complex128", "<c16"),
            ("int16", "<i2"),
            ("int32", "<i4"),
            ("int64", "<i8"),
            ("uint8", "|u1"),
            ("uint16", "<u2"),
            ("bool", "|b1"),
            ("float16", "<f2"),
            ("int8", "|i1"),
            ("uint32", "<u4"),
            ("uint64", "<u8"),
        ] {
            assert_eq!(typestr_of(dtype).unwrap(), typestr);
        }
        assert!(typestr_of("bfloat16").is_err());
    }
}
