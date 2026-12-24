//! The zip container of a `.pt` file as torch writes it: `<folder>/data.pkl`, `<folder>/data/<key>`
//! storages and `<folder>/byteorder`. The folder is whatever torch named it (the file stem), so it
//! is found from `data.pkl`. The zip reading is `npz`'s: stored members are read in place,
//! deflated ones are inflated whole. Legacy (pre-zip) files raise `Unsupported`.
//!
//! Each open parses the central directory and `data.pkl` again; a caller reading N tensors from
//! one file pays N parses (the pickle is at most `MAX_PICKLE_BYTES`).

use super::error::{Error, Result};
use super::npz::{self, Bytes, Member};
use super::pt_pickle::{self, MAX_PICKLE_BYTES};
use super::pt_value::Val;
use super::staged;
use std::os::unix::fs::FileExt;
use std::path::Path;

pub struct Archive {
    /// The unpickled root: a tensor, or a dict, list or tuple of them.
    pub root: Val,
    members: Vec<Member>,
    prefix: String,
}

/// `size` bytes of a member, refused above `cap` before any allocation.
pub fn read_capped(path: &Path, m: &Member, cap: u64) -> Result<Vec<u8>> {
    if m.size > cap {
        return Err(Error::Value(format!(
            "{} is {} bytes (limit {cap})",
            m.key, m.size
        )));
    }
    match npz::read_member(staged::open(path)?, m)? {
        Bytes::Stored(file, at) => {
            let mut buf = vec![0u8; m.size as usize];
            file.read_exact_at(&mut buf, at)?;
            Ok(buf)
        }
        Bytes::Deflated(mut st) => {
            let mut buf = vec![0u8; m.size as usize];
            st.read_exact_at(0, &mut buf, &m.key)?;
            Ok(buf)
        }
    }
}

pub fn open(path: &Path) -> Result<Archive> {
    let file = staged::open(path)?;
    let mut magic = [0u8; 2];
    let got = file.read_at(&mut magic, 0)?;
    if got < 2 || &magic != b"PK" {
        return Err(Error::Unsupported(format!(
            "{} is a legacy (non-zip) torch file; only the zip format of torch >= 1.6 is read",
            path.display()
        )));
    }
    let members = npz::members(&file)?;
    let pkl: Vec<&str> = members
        .iter()
        .map(|m| m.key.as_str())
        .filter(|k| {
            *k == "data.pkl" || (k.ends_with("/data.pkl") && !k[..k.len() - 9].contains('/'))
        })
        .collect();
    let [name] = pkl.as_slice() else {
        return Err(Error::Value(format!(
            "{} holds {} data.pkl members; a torch archive holds one",
            path.display(),
            pkl.len()
        )));
    };
    let prefix = name.strip_suffix("data.pkl").unwrap_or_default().to_owned();
    let order = format!("{prefix}byteorder");
    if let Some(m) = members.iter().find(|m| m.key == order) {
        let raw = read_capped(path, m, 16)?;
        if raw != b"little" {
            return Err(Error::Unsupported(format!(
                "{} stores {:?} byte order; only little-endian storages are read",
                path.display(),
                String::from_utf8_lossy(&raw)
            )));
        }
    }
    let pkl = members
        .iter()
        .find(|m| m.key == *name)
        .ok_or_else(|| Error::Value("data.pkl vanished".into()))?;
    let bytes = read_capped(path, pkl, MAX_PICKLE_BYTES as u64)?;
    let root = pt_pickle::load(&bytes)?;
    Ok(Archive {
        root,
        members,
        prefix,
    })
}

impl Archive {
    /// The member holding storage `key`; its size is checked by the caller against the element count.
    pub fn storage(&self, key: &str) -> Result<&Member> {
        let name = format!("{}data/{key}", self.prefix);
        self.members
            .iter()
            .find(|m| m.key == name)
            .ok_or_else(|| Error::Value(format!("storage {key:?} has no member {name:?}")))
    }
}
