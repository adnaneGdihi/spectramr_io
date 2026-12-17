//! `<subject>/<prefix>_<slice>.npy`: one record per slice file.

use super::super::super::core::error::{Error, Result};
use super::super::record::Record;
use super::walk::{Found, base};
use std::collections::HashMap;

pub fn records(files: &[Found]) -> Result<Vec<Record>> {
    let mut out: Vec<Record> = Vec::new();
    let mut per_group: HashMap<(String, String), u64> = HashMap::new();
    for f in files.iter().filter(|f| f.name().ends_with(".npy")) {
        let bad = |what: &str| Error::Value(format!("{}: {what}", f.rel));
        let parts = f.parts();
        if parts.len() < 2 {
            return Err(bad("a slice file lives in a subject directory"));
        }
        let stem = &f.name()[..f.name().len() - 4];
        let (prefix, n) = stem
            .rsplit_once('_')
            .ok_or_else(|| bad("a slice file is `<prefix>_<slice>.npy`"))?;
        let slice: u64 = n
            .parse()
            .map_err(|_| bad("the slice number after the last `_` is not an integer"))?;
        let subject = parts[parts.len() - 2];
        let mut r = base(f, &f.rel, subject, prefix);
        r.slice = Some(slice);
        *per_group
            .entry((subject.to_owned(), prefix.to_owned()))
            .or_default() += 1;
        out.push(r);
    }
    for r in &mut out {
        r.n_slices = per_group
            .get(&(r.subject_id.clone(), r.contrast.clone()))
            .copied();
    }
    Ok(out)
}
