//! NIfTI trees (the profile's `extension_set`): BIDS-named files anywhere, or flat files under
//! the root.

use super::super::super::core::error::{Error, Result};
use super::super::super::splits::identity::bids_label;
use super::super::profile::DirTag;
use super::super::record::Record;
use super::walk::{Found, base, strip_ext};

/// BIDS names: the subject is the `sub-<label>` of the path, the session and run are their
/// entities, the contrast is what follows them. A directory in `dirs` stamps the field strength
/// of the files in it; a directory in `exclude` (a link to a tree indexed elsewhere) is not read and a tag on the contrast, so two acquisitions of one subject differ.
pub fn bids(
    files: &[Found],
    dirs: &[DirTag],
    exclude: &[String],
    ext: &[String],
) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    for f in files {
        let Some(stem) = strip_ext(f.name(), ext, false) else {
            continue;
        };
        if f.dir().split('/').any(|d| exclude.iter().any(|x| x == d)) {
            continue;
        }
        let bad = |what: &str| Error::Value(format!("{}: {what}", f.rel));
        let subject = bids_label(&f.rel).ok_or_else(|| bad("a BIDS name carries `sub-<label>`"))?;
        let (mut session, mut run, mut rest) = (None, None, Vec::new());
        for e in stem.split('_') {
            match e.split_once('-') {
                Some(("sub", _)) => {}
                Some(("ses", v)) if session.is_none() && !v.is_empty() => {
                    session = Some(e.to_owned())
                }
                Some(("run", v)) if run.is_none() && !v.is_empty() => run = Some(v.to_owned()),
                _ => rest.push(e),
            }
        }
        if rest.is_empty() {
            return Err(bad(
                "a BIDS name ends with a contrast or suffix after its entities",
            ));
        }
        let tag = f
            .dir()
            .split('/')
            .find_map(|d| dirs.iter().find(|t| t.name == d));
        let mut contrast = rest.join("_");
        if let Some(t) = tag {
            contrast = format!("{contrast}_{}", t.tag);
        }
        let mut r = base(f, subject, &contrast);
        r.session = session;
        r.repetition = run;
        r.field_strength = tag.map(|t| t.field_strength);
        out.push(r);
    }
    Ok(out)
}

pub fn flat(files: &[Found], ext: &[String]) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    for f in files {
        if let Some(stem) = strip_ext(f.name(), ext, false) {
            if !f.dir().is_empty() {
                return Err(Error::Value(format!(
                    "{}: a flat NIfTI tree has its files directly under the root",
                    f.rel
                )));
            }
            out.push(base(f, stem, "image"));
        }
    }
    Ok(out)
}
