//! The precomputed NEX-registration shift store of M4Raw (#2977): `<root>/nex_shifts.json`, one
//! `(dy, dx)` per repetition of each group, keyed by the group's loaded repetition file names
//! (`shift_key`), under a header naming the estimator settings it was made with. A store made
//! with other settings is refused on read.
//!
//! One owner of the file: `data/datasets/m4raw_nex_shift_store.py` reads and writes through here.
//! A write merges into what is there under an exclusive `flock` on `nex_shifts.json.lock` (the
//! sidecar the Python writer locked, so writers of either kind exclude each other) and publishes
//! through `publish.rs`. The bytes are `json.dumps` of the owner's payload (`py_json.rs`). A
//! group already stored is never silently replaced: the same shifts are a no-op, others raise.

use super::error::{Error, Result};
use super::publish::{publish, put};
use super::py_float::float_repr;
use super::py_json::{Value, parse, string};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

pub const FILENAME: &str = "nex_shifts.json";
pub const FORMAT: i64 = 1;

/// The estimator settings a store records: `registration_slices` and `upsample`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub slices: i64,
    pub upsample: i64,
}

impl Header {
    fn fields(self) -> [(&'static str, i64); 3] {
        [
            ("format", FORMAT),
            ("registration_slices", self.slices),
            ("upsample", self.upsample),
        ]
    }
}

/// Group key -> one `(dy, dx)` per repetition, sorted by key as the file is.
pub type Groups = BTreeMap<String, Vec<(f64, f64)>>;

/// The file's bytes for `groups`: `json.dumps({**header, "groups": {sorted groups}})`.
pub fn render(h: Header, groups: &Groups) -> Result<String> {
    // About 30 bytes a shift and 60 a key: one allocation for a typical store.
    let shifts: usize = groups.values().map(Vec::len).sum();
    let mut out = String::with_capacity(96 + 60 * groups.len() + 30 * shifts);
    out.push('{');
    for (name, v) in h.fields() {
        out.push_str(&format!("\"{name}\": {v}, "));
    }
    out.push_str("\"groups\": {");
    for (i, (k, shifts)) in groups.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        string(k, &mut out);
        out.push_str(": [");
        for (j, &(dy, dx)) in shifts.iter().enumerate() {
            out.push_str(if j > 0 { ", [" } else { "[" });
            float_repr(dy, &mut out).map_err(|e| shift_err(k, e))?;
            out.push_str(", ");
            float_repr(dx, &mut out).map_err(|e| shift_err(k, e))?;
            out.push(']');
        }
        out.push(']');
    }
    out.push_str("}}");
    Ok(out)
}

fn shift_err(key: &str, e: Error) -> Error {
    Error::Value(format!("[M4Raw] shifts of {key:?}: {e}"))
}

/// Refuses a group no reader could use: an empty key, no shifts, or a non-finite one.
pub fn check_group(key: &str, shifts: &[(f64, f64)]) -> Result<()> {
    if key.is_empty() || shifts.is_empty() {
        return Err(Error::Value(format!(
            "[M4Raw] a shift-store group needs a key and at least one (dy, dx); got {key:?} with {} shift(s)",
            shifts.len()
        )));
    }
    if let Some(s) = shifts
        .iter()
        .find(|(y, x)| !(y.is_finite() && x.is_finite()))
    {
        return Err(shift_err(key, Error::Value(format!("{s:?} is not finite"))));
    }
    Ok(())
}

/// A header value as Python's `repr` of what `json.loads` gave (`None` when absent).
fn header_repr(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::Num(_, text)) => text.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.into(),
        Some(other) => format!("{other:?}"),
    }
}

/// The groups of a store's text, refusing one written with settings other than `h`.
pub fn parse_store(text: &str, h: Header, path: &Path) -> Result<Groups> {
    let bad = |what: String| Error::Value(format!("{}: {what}", path.display()));
    let Value::Obj(top) = parse(text).map_err(|e| bad(e.to_string()))? else {
        return Err(bad("not a JSON object".into()));
    };
    // `json.loads` keeps the last of a repeated key.
    let get = |k: &str| top.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v);
    let same = h
        .fields()
        .iter()
        .all(|&(k, want)| matches!(get(k), Some(Value::Num(v, _)) if *v == want as f64));
    if !same {
        let seen: Vec<String> = h
            .fields()
            .iter()
            .map(|(k, _)| format!("'{k}': {}", header_repr(get(k))))
            .collect();
        let want: Vec<String> = h
            .fields()
            .iter()
            .map(|(k, v)| format!("'{k}': {v}"))
            .collect();
        return Err(Error::Value(format!(
            "{} was written with {{{}}}, this loader estimates with {{{}}}; write the store again \
             with scripts/precompute_m4raw_nex_shifts.py.",
            path.display(),
            seen.join(", "),
            want.join(", ")
        )));
    }
    let Some(Value::Obj(groups)) = get("groups") else {
        return Err(bad("'groups' is not an object".into()));
    };
    let mut out = Groups::new();
    for (k, v) in groups {
        let Value::Arr(rows) = v else {
            return Err(bad(format!("group {k:?} is not a list")));
        };
        let mut shifts = Vec::with_capacity(rows.len());
        for row in rows {
            let Value::Arr(p) = row else {
                return Err(bad(format!("group {k:?}: every shift is a [dy, dx] pair")));
            };
            let [Value::Num(y, _), Value::Num(x, _)] = p.as_slice() else {
                return Err(bad(format!("group {k:?}: every shift is a [dy, dx] pair")));
            };
            shifts.push((*y, *x));
        }
        check_group(k, &shifts).map_err(|e| bad(e.to_string()))?;
        out.insert(k.clone(), shifts);
    }
    Ok(out)
}

/// Every group under `root`; empty when nothing has been written there.
pub fn read(root: &Path, h: Header) -> Result<Groups> {
    let path = root.join(FILENAME);
    match fs::read_to_string(&path) {
        Ok(text) => parse_store(&text, h, &path),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Groups::new()),
        Err(e) => Err(Error::Io(format!("cannot read {}: {e}", path.display()))),
    }
}

/// An exclusive `flock` on `path`, held until the file is dropped.
fn lock(path: &Path) -> Result<File> {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
        .map_err(|e| Error::Io(format!("cannot open {}: {e}", path.display())))?;
    loop {
        // SAFETY: `f` owns a valid descriptor for the call.
        if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(f);
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(Error::Io(format!("cannot lock {}: {e}", path.display())));
        }
    }
}

/// Merges `new` into the store under `root` and publishes it; the store's path.
///
/// Every group is checked before anything is locked. A group already stored with other shifts
/// raises and nothing is written: a store is extended, never rewritten in place.
pub fn write(root: &Path, h: Header, new: Groups) -> Result<PathBuf> {
    for (k, v) in &new {
        check_group(k, v)?;
    }
    fs::create_dir_all(root)
        .map_err(|e| Error::Io(format!("cannot create {}: {e}", root.display())))?;
    let path = root.join(FILENAME);
    let _held = lock(&root.join(format!("{FILENAME}.lock")))?;
    let mut merged = read(root, h)?;
    for (k, v) in new {
        match merged.get(&k) {
            Some(old) if !same_bits(old, &v) => {
                return Err(Error::Value(format!(
                    "[M4Raw] {} already holds other shifts for {k:?} ({old:?}, given {v:?}); a \
                     store is extended, never rewritten: write the changed groups to a new directory.",
                    path.display()
                )));
            }
            Some(_) => {}
            None => {
                merged.insert(k, v);
            }
        }
    }
    let text = render(h, &merged)?;
    publish(&path, |f| put(f, text.as_bytes(), FILENAME))?;
    Ok(path)
}

fn same_bits(a: &[(f64, f64)], b: &[(f64, f64)]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(p, q)| p.0.to_bits() == q.0.to_bits() && p.1.to_bits() == q.1.to_bits())
}

#[cfg(test)]
#[path = "shift_store_tests.rs"]
mod tests;
