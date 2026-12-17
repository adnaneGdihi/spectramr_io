//! BART `<name>.cfl` with its `<name>.hdr`; a lone half raises.

use super::super::super::core::error::{Error, Result};
use super::super::record::Record;
use super::walk::{Ext, Found, base};
use std::collections::HashSet;

pub fn records(files: &[Found], ext: Ext) -> Result<Vec<Record>> {
    let have: HashSet<&str> = files.iter().map(|f| f.rel.as_str()).collect();
    let mut out = Vec::new();
    for f in files {
        let (stem, mate, is_cfl) = if let Some(s) = ext.strip(&f.rel) {
            (s, format!("{s}.hdr"), true)
        } else if let Some(s) = f.rel.strip_suffix(".hdr") {
            (s, format!("{s}.cfl"), false)
        } else {
            continue;
        };
        if !have.contains(mate.as_str()) {
            return Err(Error::Value(format!(
                "{}: its pair {mate} is missing; a cfl is read with its hdr",
                f.rel
            )));
        }
        if is_cfl {
            let name = stem.rsplit('/').next().unwrap_or(stem);
            out.push(base(f, name, "cfl"));
        }
    }
    Ok(out)
}
