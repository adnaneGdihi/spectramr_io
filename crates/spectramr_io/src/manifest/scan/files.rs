//! One record per file with a listed extension. The subject is a BIDS `sub-<label>` in the
//! path, else the file stem, which is a guess about identity the profile's notes say so.

use super::super::super::core::error::{Error, Result};
use super::super::super::splits::identity::bids_label;
use super::super::record::Record;
use super::walk::{Ext, Found, base, split_hint};

pub fn records(files: &[Found], ext: Ext) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    for f in files {
        let name = f.name();
        let Some(stem) = ext.strip(name) else {
            continue;
        };
        if stem.is_empty() {
            return Err(Error::Value(format!(
                "{}: a file named only its extension",
                f.rel
            )));
        }
        let contrast = f
            .dir()
            .rsplit('/')
            .next()
            .filter(|d| !d.is_empty())
            .unwrap_or("data");
        let mut r = base(f, bids_label(&f.rel).unwrap_or(stem), contrast);
        r.split_hint = split_hint(f).map(str::to_owned);
        out.push(r);
    }
    Ok(out)
}
