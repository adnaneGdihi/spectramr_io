//! NIfTI trees: BIDS-named files anywhere, or flat files under the root.

use super::super::super::core::error::{Error, Result};
use super::super::record::Record;
use super::walk::{Found, base};

fn stem(name: &str) -> Option<&str> {
    name.strip_suffix(".nii.gz")
        .or_else(|| name.strip_suffix(".nii"))
}

pub fn bids(files: &[Found]) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    for f in files {
        let Some(stem) = stem(f.name()) else { continue };
        let bad = |what: &str| Error::Value(format!("{}: {what}", f.rel));
        let mut subject = None;
        let (mut session, mut run, mut rest) = (None, None, Vec::new());
        for e in stem.split('_') {
            match e.split_once('-') {
                Some(("sub", v)) if subject.is_none() && !v.is_empty() => {
                    subject = Some(format!("sub-{v}"))
                }
                Some(("ses", v)) if session.is_none() && !v.is_empty() => {
                    session = Some(e.to_owned())
                }
                Some(("run", v)) if run.is_none() && !v.is_empty() => run = Some(v.to_owned()),
                _ => rest.push(e),
            }
        }
        let subject = subject.ok_or_else(|| bad("a BIDS name starts with `sub-<label>`"))?;
        if rest.is_empty() {
            return Err(bad(
                "a BIDS name ends with a contrast or suffix after its entities",
            ));
        }
        let mut r = base(f, &f.rel, &subject, &rest.join("_"));
        r.session = session;
        r.repetition = run;
        out.push(r);
    }
    Ok(out)
}

pub fn flat(files: &[Found]) -> Result<Vec<Record>> {
    let mut out = Vec::new();
    for f in files {
        if let Some(stem) = stem(f.name()) {
            if f.parts().len() != 1 {
                return Err(Error::Value(format!(
                    "{}: a flat NIfTI tree has its files directly under the root",
                    f.rel
                )));
            }
            out.push(base(f, &f.rel, stem, "image"));
        }
    }
    Ok(out)
}
