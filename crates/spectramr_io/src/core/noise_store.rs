//! The precomputed self-calibrated `Sigma_n` store of M4Raw (#3117): `<root>/noise_covariance.json`,
//! one `(C, C)` complex covariance per repetition group, under a header naming everything the fit
//! depends on. A store made with other settings is refused on read.
//!
//! Layout and merge as `data/datasets/m4raw_noise_covariance_store.py` (`write_covariances`): the
//! load-merge-publish runs under an exclusive `flock` on `noise_covariance.json.lock`, the sidecar
//! the Python writer locks, and a group given again replaces the stored one (the precompute
//! script refits only what is absent). The bytes are `json.dumps` of the owner's payload
//! (`py_json.rs`); each entry is the float32 value written as the double Python's `tolist()` gives.

use super::error::{Error, Result};
use super::publish::{publish, put};
use super::py_json::{Value, float_repr, parse, string};
use num_complex::Complex;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

pub const FILENAME: &str = "noise_covariance.json";
pub const FORMAT: i64 = 1;

/// `DEFAULT_CALIBRATION` of `scan_coil_calibration.py`: the ESPIRiT settings every per-scan
/// consumer uses, recorded in the header so a store fitted with others is refused.
pub const ACS_SIZE: i64 = 24;
pub const KERNEL_SIZE: i64 = 6;
pub const EIGEN_THRESHOLD: f64 = 0.95;

/// What the header records besides the calibration: the slice count and the support policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub fit_slices: i64,
    pub support_policy: String,
}

/// The settings a store header records, as read: `None` where the field is absent or of another
/// kind. The `stored`/`requested` pair of a [`SettingsMismatch`].
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub format: Option<f64>,
    pub fit_slices: Option<f64>,
    pub support_policy: Option<String>,
    pub acs_size: Option<f64>,
    pub kernel_size: Option<f64>,
    pub eigen_threshold: Option<f64>,
}

/// A store fitted with other settings than the reader's; the one condition with its own type.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsMismatch {
    pub message: String,
    pub stored: Settings,
    pub requested: Settings,
}

/// A store read or write failure: a settings mismatch, or any other error.
#[derive(Debug)]
pub enum StoreError {
    Mismatch(Box<SettingsMismatch>),
    Other(Error),
}

impl From<Error> for StoreError {
    fn from(e: Error) -> Self {
        Self::Other(e)
    }
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mismatch(m) => f.write_str(&m.message),
            Self::Other(e) => e.fmt(f),
        }
    }
}

type StoreResult<T> = std::result::Result<T, StoreError>;

/// One group: the fitted file's name and its `(C, C)` complex64 covariance, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub file: String,
    pub c: usize,
    pub sigma: Vec<Complex<f32>>,
}

/// Group key -> entry, sorted by key as the file is.
pub type Groups = BTreeMap<String, Entry>;

/// Refuses a group no reader could use: an empty key, a non-square or non-finite matrix.
pub fn check_group(key: &str, e: &Entry) -> Result<()> {
    let bad = |what: &str| Error::Value(format!("[M4Raw] covariance of {key:?}: {what}"));
    if key.is_empty() || e.file.is_empty() {
        return Err(bad("needs a group key and the fitted file's name"));
    }
    if e.c == 0 || e.sigma.len() != e.c * e.c {
        return Err(bad(&format!(
            "is (C, C), got {} values for C={}",
            e.sigma.len(),
            e.c
        )));
    }
    if e.sigma
        .iter()
        .any(|z| !(z.re.is_finite() && z.im.is_finite()))
    {
        return Err(bad("is not finite"));
    }
    Ok(())
}

fn plane(e: &Entry, imag: bool, out: &mut String) -> Result<()> {
    out.push('[');
    for (i, row) in e.sigma.chunks_exact(e.c).enumerate() {
        out.push_str(if i > 0 { ", [" } else { "[" });
        for (j, z) in row.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            float_repr(f64::from(if imag { z.im } else { z.re }), out)?;
        }
        out.push(']');
    }
    out.push(']');
    Ok(())
}

/// The file's bytes: `json.dumps({**fit_header, "groups": {sorted groups}})`.
pub fn render(h: &Header, groups: &Groups) -> Result<String> {
    let mut out = String::with_capacity(256 + 400 * groups.len());
    out.push_str(&format!(
        "{{\"format\": {FORMAT}, \"fit_slices\": {}, \"support_policy\": ",
        h.fit_slices
    ));
    string(&h.support_policy, &mut out);
    out.push_str(&format!(
        ", \"calibration\": {{\"acs_size\": {ACS_SIZE}, \"eigen_threshold\": "
    ));
    float_repr(EIGEN_THRESHOLD, &mut out)?;
    out.push_str(&format!(
        ", \"kernel_size\": {KERNEL_SIZE}}}, \"groups\": {{"
    ));
    for (n, (k, e)) in groups.iter().enumerate() {
        if n > 0 {
            out.push_str(", ");
        }
        string(k, &mut out);
        out.push_str(": {\"file\": ");
        string(&e.file, &mut out);
        out.push_str(", \"re\": ");
        plane(e, false, &mut out)?;
        out.push_str(", \"im\": ");
        plane(e, true, &mut out)?;
        out.push('}');
    }
    out.push_str("}}");
    Ok(out)
}

fn num(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Num(x, _)) => Some(*x),
        _ => None,
    }
}

/// The groups of a store's text, refusing one fitted with settings other than `h`'s.
pub fn parse_store(text: &str, h: &Header, path: &Path) -> StoreResult<Groups> {
    let bad = |what: String| Error::Value(format!("{}: {what}", path.display()));
    let Value::Obj(top) = parse(text).map_err(|e| bad(e.to_string()))? else {
        return Err(bad("not a JSON object".into()).into());
    };
    // `json.loads` keeps the last of a repeated key.
    let get = |k: &str| top.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v);
    let cal = match get("calibration") {
        Some(Value::Obj(o)) => o.iter().rev().fold(BTreeMap::new(), |mut m, (k, v)| {
            m.entry(k.as_str()).or_insert(v);
            m
        }),
        _ => BTreeMap::new(),
    };
    let stored = Settings {
        format: num(get("format")),
        fit_slices: num(get("fit_slices")),
        support_policy: match get("support_policy") {
            Some(Value::Str(s)) => Some(s.clone()),
            _ => None,
        },
        acs_size: num(cal.get("acs_size").copied()),
        kernel_size: num(cal.get("kernel_size").copied()),
        eigen_threshold: num(cal.get("eigen_threshold").copied()),
    };
    let requested = Settings {
        format: Some(FORMAT as f64),
        fit_slices: Some(h.fit_slices as f64),
        support_policy: Some(h.support_policy.clone()),
        acs_size: Some(ACS_SIZE as f64),
        kernel_size: Some(KERNEL_SIZE as f64),
        eigen_threshold: Some(EIGEN_THRESHOLD),
    };
    if stored != requested || cal.len() != 3 {
        let message = format!(
            "{} was fitted with other settings than this loader's (fit_slices={}, \
             support_policy={:?}, acs_size={ACS_SIZE}, kernel_size={KERNEL_SIZE}, \
             eigen_threshold={EIGEN_THRESHOLD}); write the store again with \
             scripts/precompute_m4raw_noise_covariance.py.",
            path.display(),
            h.fit_slices,
            h.support_policy
        );
        return Err(StoreError::Mismatch(Box::new(SettingsMismatch {
            message,
            stored,
            requested,
        })));
    }
    let Some(Value::Obj(groups)) = get("groups") else {
        return Err(bad("'groups' is not an object".into()).into());
    };
    let mut out = Groups::new();
    for (k, v) in groups {
        out.insert(k.clone(), entry_of(k, v).map_err(|e| bad(e.to_string()))?);
    }
    Ok(out)
}

fn matrix(k: &str, name: &str, v: Option<&Value>) -> Result<(usize, Vec<f32>)> {
    let bad = || Error::Value(format!("group {k:?}: {name} is not a square list of lists"));
    let Some(Value::Arr(rows)) = v else {
        return Err(bad());
    };
    let mut flat = Vec::new();
    for r in rows {
        let Value::Arr(r) = r else { return Err(bad()) };
        if r.len() != rows.len() {
            return Err(bad());
        }
        for x in r {
            flat.push(num(Some(x)).ok_or_else(bad)? as f32);
        }
    }
    Ok((rows.len(), flat))
}

fn entry_of(k: &str, v: &Value) -> Result<Entry> {
    let Value::Obj(o) = v else {
        return Err(Error::Value(format!("group {k:?} is not an object")));
    };
    let get = |n: &str| o.iter().rev().find(|(m, _)| m == n).map(|(_, v)| v);
    let Some(Value::Str(file)) = get("file") else {
        return Err(Error::Value(format!("group {k:?} has no 'file'")));
    };
    let ((c, re), (c2, im)) = (matrix(k, "re", get("re"))?, matrix(k, "im", get("im"))?);
    if c != c2 {
        return Err(Error::Value(format!(
            "group {k:?}: re and im differ in size"
        )));
    }
    let sigma = re
        .iter()
        .zip(&im)
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let e = Entry {
        file: file.clone(),
        c,
        sigma,
    };
    check_group(k, &e)?;
    Ok(e)
}

/// Every group under `root`; empty when nothing has been written there.
pub fn read(root: &Path, h: &Header) -> StoreResult<Groups> {
    let path = root.join(FILENAME);
    match fs::read_to_string(&path) {
        Ok(text) => parse_store(&text, h, &path),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Groups::new()),
        Err(e) => Err(Error::Io(format!("cannot read {}: {e}", path.display())).into()),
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

/// Merges `new` into the store under `root` (a group given again replaces the stored one) and
/// publishes it atomically; the store's path. Every group is checked before anything is locked.
pub fn write(root: &Path, h: &Header, new: Groups) -> StoreResult<PathBuf> {
    for (k, e) in &new {
        check_group(k, e)?;
    }
    fs::create_dir_all(root)
        .map_err(|e| Error::Io(format!("cannot create {}: {e}", root.display())))?;
    let path = root.join(FILENAME);
    let _held = lock(&root.join(format!("{FILENAME}.lock")))?;
    let mut merged = read(root, h)?;
    merged.extend(new);
    let text = render(h, &merged)?;
    publish(&path, |f| put(f, text.as_bytes(), FILENAME))?;
    Ok(path)
}

#[cfg(test)]
#[path = "noise_store_tests.rs"]
mod tests;
