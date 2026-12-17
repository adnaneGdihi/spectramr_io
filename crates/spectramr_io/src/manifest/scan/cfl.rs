//! BART `<name>.cfl` with its `<name>.hdr`; a lone half raises.

use super::super::super::core::error::{Error, Result};
use super::super::record::Record;
use super::walk::{Found, base};
use std::collections::HashSet;

pub fn records(files: &[Found]) -> Result<Vec<Record>> {
    let have: HashSet<&str> = files.iter().map(|f| f.rel.as_str()).collect();
    let mut out = Vec::new();
    for f in files {
        let (stem, mate) = if let Some(s) = f.rel.strip_suffix(".cfl") {
            (s, format!("{s}.hdr"))
        } else if let Some(s) = f.rel.strip_suffix(".hdr") {
            (s, format!("{s}.cfl"))
        } else {
            continue;
        };
        if !have.contains(mate.as_str()) {
            return Err(Error::Value(format!(
                "{}: its pair {mate} is missing; a cfl is read with its hdr",
                f.rel
            )));
        }
        if f.rel.ends_with(".cfl") {
            let name = stem.rsplit('/').next().unwrap_or(stem);
            out.push(base(f, &f.rel, name, "cfl"));
        }
    }
    Ok(out)
}
