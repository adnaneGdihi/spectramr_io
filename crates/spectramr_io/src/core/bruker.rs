//! Bruker ParaVision raw data (`fid`, `rawdata.job0`) as a `Reader`: the stored scans as
//! complex64 `[line, channel, sample]`, as the TWIX and ISMRMRD readers return theirs.
//!
//! The path names the binary file, or the experiment folder that holds it beside `acqp` and
//! `method`; in a folder the selector key names the file (`"fid"`, `"rawdata.job0"`), needed only
//! when both exist. `bruker_layout.rs` finds the scans, `bruker_order.rs` says what each holds.
//! Scans are returned as stored, in acquisition order: k-space is not sorted, an EPI train is one
//! long line whose odd echoes are not reversed, and the digital filter's group delay
//! (`group_delay_samples`) is not removed.
//!
//! Peak memory: the output plus one batch per thread (`raw_vectors.rs`), the parameter files and
//! 24 bytes per selected line. The output is at most twice the file, which must hold every scan
//! that the parameters declare. Not verified on a scanner's own binary file.

use super::bruker_attrs;
use super::bruker_layout::{Experiment, Scans, fid, rawdata};
use super::bruker_order::Order;
use super::dtype::DType;
use super::error::{Error, Result};
use super::raw_vectors;
use super::reader::{Attrs, Layout, Order as Memory, Reader};
use super::select::{Dim, Selector, out_shape, resolve};
use super::staged;
use std::fs::File;
use std::path::{Path, PathBuf};

pub struct Bruker {
    file: File,
    /// The binary's file name.
    pub(super) name: String,
    pub(super) exp: Experiment,
    pub(super) scans: Scans,
    pub(super) order: Option<Order>,
    pub(super) dims: [Dim; 3],
    shape: Vec<usize>,
}

/// The raw binary `path` names, directly or as the experiment folder.
fn binary(path: &Path, key: Option<&str>) -> Result<PathBuf> {
    if !path.is_dir() {
        return match key {
            None => Ok(path.to_owned()),
            Some(k) => Err(Error::Value(format!(
                "key {k:?} names a file of an experiment folder, but the path is a file"
            ))),
        };
    }
    if let Some(k) = key {
        if k != "fid" && !k.starts_with("rawdata.") || k.contains(['/', '\\']) {
            return Err(Error::Key(format!(
                "{k:?} is no raw data file name (fid or rawdata.<job>)"
            )));
        }
        return Ok(path.join(k));
    }
    let found: Vec<_> = ["fid", "rawdata.job0"]
        .into_iter()
        .filter(|n| path.join(n).is_file())
        .collect();
    match found.as_slice() {
        [one] => Ok(path.join(one)),
        [] => Err(Error::Value(format!(
            "{} holds neither fid nor rawdata.job0",
            path.display()
        ))),
        many => Err(Error::Value(format!(
            "{} holds {many:?}; name one with key=...",
            path.display()
        ))),
    }
}

impl Reader for Bruker {
    const FORMAT: &'static str = "bruker";

    fn open(path: &Path, sel: &Selector) -> Result<Self> {
        let path = binary(path, sel.key.as_deref())?;
        let name = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let exp = Experiment::read(path.parent().unwrap_or(Path::new("")))?;
        let file = staged::open(&path)?;
        let len = file.metadata()?.len();
        let scans = match name.strip_prefix("rawdata.") {
            Some(job) => rawdata(&exp, job, len)?,
            None if name == "fid" => fid(&exp, len)?,
            None => {
                return Err(Error::Unsupported(format!(
                    "{name:?} (fid and rawdata.<job> are read)"
                )));
            }
        };
        let dims = resolve(
            &sel.items,
            &[scans.count, scans.channels, scans.stored.samples],
        )?;
        let shape = out_shape(&dims);
        let dims = dims
            .try_into()
            .map_err(|_| Error::Value("a raw selection has three axes".into()))?;
        Ok(Bruker {
            file,
            name,
            order: Order::new(&exp, scans.count)?,
            exp,
            scans,
            dims,
            shape,
        })
    }

    fn layout(&self) -> Layout {
        Layout {
            dtype: DType::C64,
            shape: self.shape.clone(),
            order: Memory::C,
        }
    }

    fn attrs(&self) -> Result<Attrs> {
        bruker_attrs::attrs(self)
    }

    fn read_into(self, out: &mut [u8]) -> Result<()> {
        let s = self.scans;
        raw_vectors::read(&self.file, s.stored, self.dims, |l, c| s.at(l, c), out)
    }
}

#[cfg(test)]
#[path = "bruker_tests.rs"]
mod tests;
