//! A manifest on disk: the strict read with its file-level refusals, and the write.

use super::super::core::error::{Error, Result};
use super::digest::sha256_hex;
use super::model::{Manifest, parse};
use super::write::manifest_text;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct Read {
    pub manifest: Manifest,
    /// sha256 of the file's bytes.
    pub sha256: String,
    /// Where the record paths start: `data_root`, or the manifest's directory when it is `""`.
    pub root: PathBuf,
}

/// Refuses by file name what is no manifest: a pickle or an archive.
pub fn refuse_kind(path: &Path) -> Result<()> {
    let name = path.to_string_lossy().to_ascii_lowercase();
    for (ext, why) in [
        (
            ".pkl",
            "a pickle manifest is not read; regenerate it with `manifest_build`",
        ),
        (
            ".pickle",
            "a pickle manifest is not read; regenerate it with `manifest_build`",
        ),
        (
            ".zip",
            "an unextracted zip is not a manifest; extract it and point at the directory",
        ),
    ] {
        if name.ends_with(ext) {
            return Err(Error::Value(format!("{}: {why}", path.display())));
        }
    }
    Ok(())
}

pub fn read(path: &Path) -> Result<Read> {
    refuse_kind(path)?;
    let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let file = path.display().to_string();
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| Error::Value(format!("manifest {file}: not UTF-8")))?;
    let manifest = parse(text, &file)?;
    let root = if manifest.data_root.is_empty() {
        path.parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    } else {
        PathBuf::from(&manifest.data_root)
    };
    if !root.is_dir() {
        return Err(Error::Value(format!(
            "manifest {file}: data_root {:?} does not exist on this machine",
            root.display().to_string()
        )));
    }
    Ok(Read {
        sha256: sha256_hex(&[&bytes]),
        manifest,
        root,
    })
}

/// Writes `m` to `path` and returns the sha256 of the bytes written.
pub fn write(path: &Path, m: &Manifest) -> Result<String> {
    refuse_kind(path)?;
    let text = manifest_text(m)?;
    std::fs::write(path, &text).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    Ok(sha256_hex(&[text.as_bytes()]))
}
