//! HDF5 trees (the profile's `extension_set`), one record per file, identity from the file name.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::m4raw_split::parse_file_id;
use super::super::profile::Naming;
use super::super::record::Record;
use super::walk::{Found, base, split_hint, strip_ext};

/// `file_brain_<CONTRAST>_<n>_<scan id>`: the contrast and the scan id.
fn fastmri(stem: &str) -> Option<(&str, &str)> {
    let p: Vec<&str> = stem.split('_').collect();
    let ok = p.len() == 5 && p[0] == "file" && p[1] == "brain" && !p[2].is_empty();
    (ok && !p[4].is_empty() && p[4].bytes().all(|b| b.is_ascii_digit())).then(|| (p[2], p[4]))
}

pub fn records(
    files: &[Found],
    naming: Naming,
    exclude: &[String],
    ext: &[String],
) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    let kept = |f: &&Found| !f.dir().split('/').any(|d| exclude.iter().any(|x| x == d));
    for (f, stem) in files
        .iter()
        .filter(kept)
        .filter_map(|f| Some((f, strip_ext(f.name(), ext, false)?)))
    {
        let refuse = |what: &str| Error::Value(format!("{}: {what}", f.rel));
        let mut r = match naming {
            Naming::Fastmri => {
                let (contrast, subject) = fastmri(stem).ok_or_else(|| {
                    refuse("not a fastMRI brain file name `file_brain_<contrast>_<n>_<id>`")
                })?;
                base(f, subject, contrast)
            }
            Naming::M4Raw => {
                let id = parse_file_id(stem);
                let patient = id.release_patient().ok_or_else(|| {
                    refuse("not an M4Raw release name `<10 digits>_<contrast><NN>`")
                })?;
                let mut r = base(f, patient, &id.contrast);
                r.repetition = Some(id.repetition.clone());
                r
            }
        };
        r.split_hint = split_hint(f).map(str::to_owned);
        out.push(r);
    }
    Ok(out)
}
