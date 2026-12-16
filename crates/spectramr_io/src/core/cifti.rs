//! CIFTI-2 dense data (`.dscalar.nii`, `.dtseries.nii`, ...) as nibabel's
//! `np.asarray(nib.load(p).get_fdata(), dtype=float32)` gives it. The matrix is a NIfTI-2 volume
//! whose first four dims are 1; the array shape is `dim[5..]`, first axis fastest, as nibabel's
//! `Cifti2Image` reshapes it. Scaling is the NIfTI reader's (`f32(f64(x) * slope + inter)`); an
//! unscaled stored type goes through float64 to float32 as `get_fdata` does.
//!
//! Peak memory: the float32 output, plus the stored bytes for a non-float32 or scaled file, plus
//! the extension text. Differences from nibabel, each pinned in `tests/test_cifti.py`: the
//! CIFTI-2 XML is checked only for its `CIFTI` root and `Version="2"` (nibabel parses the whole
//! matrix and checks its mappings against the shape); the leading dims must all be 1 (nibabel
//! raises on a reshape that does not fit); a NIfTI-1 header raises; a complex file raises.

use super::dtype::{DType, as_bytes_mut};
use super::error::{Error, Result};
use super::f32_decode::decode;
use super::limits::try_zeroed;
use super::nifti_data::{Opened, Select, open, read_input};
use super::nifti_gzip::Stream;
use super::xml_scan::{Event, Scanner};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// The extension code of a CIFTI XML.
const CIFTI_ECODE: i64 = 32;

pub struct Cifti {
    /// `dim[5..]`; the values are in column-major order.
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

fn bad<T>(what: String) -> Result<T> {
    Err(Error::Value(format!("CIFTI: {what}")))
}

/// The bytes of the first extension with code 32, read at their place in the (inflated) file.
fn payload(path: &Path, o: &Opened) -> Result<Vec<u8>> {
    // The extension records start after the 540-byte header and the 4-byte flag.
    let mut at = 544u64;
    let mut found = None;
    for &(code, size) in &o.extensions {
        if code == CIFTI_ECODE {
            found = Some((at + 8, (size - 8) as usize));
            break;
        }
        at += size as u64;
    }
    let Some((start, len)) = found else {
        return bad("the NIfTI-2 header has no CIFTI-2 extension (ecode 32)".into());
    };
    let file = File::open(path)?;
    let mut raw = try_zeroed::<u8>(len, "the CIFTI extension")?;
    let mut magic = [0u8; 2];
    let gz = file.read_at(&mut magic, 0)? == 2 && magic == [0x1f, 0x8b];
    let got = if gz {
        let mut s = Stream::of_file(&file);
        if s.skip(start as usize)? == start as usize {
            s.read_up_to(&mut raw)?
        } else {
            0
        }
    } else {
        let mut got = 0;
        while got < len {
            match file.read_at(&mut raw[got..], start + got as u64)? {
                0 => break,
                n => got += n,
            }
        }
        got
    };
    if got != len {
        return bad("the file ends inside the CIFTI extension".into());
    }
    Ok(raw)
}

/// Raise unless `xml` is a `CIFTI` document of major version 2.
fn check_version(xml: &[u8]) -> Result<()> {
    // The extension is padded to a multiple of 16 bytes with NULs.
    let end = xml.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    let text =
        std::str::from_utf8(&xml[..end]).or_else(|_| bad("the extension is not UTF-8".into()))?;
    for ev in Scanner::new(text) {
        if let Event::Start { name, attrs, .. } = ev? {
            if name != "CIFTI" {
                return bad(format!("the extension's root is <{name}>, not <CIFTI>"));
            }
            let v = attrs.get("Version").unwrap_or("");
            let mut parts = v.split('.');
            let digits = |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
            let ok = parts.next() == Some("2") && parts.all(digits);
            return if ok {
                Ok(())
            } else {
                bad(format!("Version {v:?} is not 2"))
            };
        }
    }
    bad("the extension has no <CIFTI> element".into())
}

/// The whole data matrix of the CIFTI-2 file at `path` as float32.
pub fn read_cifti(path: &Path) -> Result<Cifti> {
    let o = open(read_input(path, Select::All)?, Select::All)?;
    let h = &o.header;
    if h.version != 2 {
        return bad(format!(
            "a CIFTI-2 file has a NIfTI-2 header, this is NIfTI-{}",
            h.version
        ));
    }
    if h.dims.len() < 5 || h.dims[..4].iter().any(|&d| d != 1) {
        return bad(format!("NIfTI dims {:?} are not (1, 1, 1, 1, ...)", h.dims));
    }
    check_version(&payload(path, &o)?)?;
    let shape = h.dims[4..].to_vec();
    let (dtype, n) = (o.out_dtype(), o.n_elems);
    let data = if dtype == DType::F32 {
        let mut v = try_zeroed::<f32>(n, "the CIFTI data")?;
        o.fill(as_bytes_mut(&mut v))?;
        v
    } else if dtype.is_complex() {
        return bad(format!(
            "a {} CIFTI cannot be read as float32",
            dtype.name()
        ));
    } else {
        let mut raw = try_zeroed::<u8>(n * dtype.size(), "the CIFTI data")?;
        o.fill(&mut raw)?;
        decode(dtype, &raw, cfg!(target_endian = "big"), true)?
    };
    Ok(Cifti { shape, data })
}

#[cfg(test)]
#[path = "cifti_tests.rs"]
mod tests;
