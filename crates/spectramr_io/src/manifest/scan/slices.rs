//! `<subject>/<prefix>_<slice>.npy`: one record per slice file.

use super::super::super::core::error::{Error, Result};
use super::super::record::Record;
use super::walk::{Found, base};
use std::collections::HashMap;

pub fn records(files: &[Found]) -> Result<Vec<Record>> {
    let mut out: Vec<Record> = Vec::new();
    let mut group_of: HashMap<(&str, &str), usize> = HashMap::new();
    let (mut ids, mut counts) = (Vec::new(), Vec::<u64>::new());
    for f in files.iter().filter(|f| f.name().ends_with(".npy")) {
        let bad = |what: &str| Error::Value(format!("{}: {what}", f.rel));
        let subject = f
            .dir()
            .rsplit('/')
            .next()
            .filter(|d| !d.is_empty())
            .ok_or_else(|| bad("a slice file lives in a subject directory"))?;
        let stem = &f.name()[..f.name().len() - 4];
        let (prefix, n) = stem
            .rsplit_once('_')
            .ok_or_else(|| bad("a slice file is `<prefix>_<slice>.npy`"))?;
        let slice: u64 = n
            .parse()
            .map_err(|_| bad("the slice number after the last `_` is not an integer"))?;
        let mut r = base(f, subject, prefix);
        r.slice = Some(slice);
        let next = counts.len();
        let g = *group_of.entry((subject, prefix)).or_insert(next);
        if g == next {
            counts.push(0);
        }
        counts[g] += 1;
        ids.push(g);
        out.push(r);
    }
    for (r, g) in out.iter_mut().zip(ids) {
        r.n_slices = Some(counts[g]);
    }
    Ok(out)
}
