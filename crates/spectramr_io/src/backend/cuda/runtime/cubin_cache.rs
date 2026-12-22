//! The opt-in on-disk cache of compiled kernel modules: one file per module, architecture, NVRTC
//! build and flag set, named by the SHA-256 of all of them and of the source, so an edited kernel
//! or another toolchain never reads an old file. Off until [`set_dir`] names a directory.
//!
//! A file is the SHA-256 hex of the cubin, then the cubin. A damaged file is compiled again and
//! replaced; a directory that cannot be read or written raises. The files are code the GPU runs:
//! the directory must be writable only by accounts trusted to run code as this one.

use super::libs::{Libs, Nvrtc};
use super::rt::{Module, compile, rt};
use crate::core::error::{Error, Result};
use crate::core::publish::publish;
use crate::core::sha256::sha256_hex;
use std::ffi::CStr;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Hex digits of a SHA-256.
const DIGEST: usize = 64;

/// The directory and how many modules this process read from it and compiled into it.
struct Cache {
    dir: PathBuf,
    read: usize,
    compiled: usize,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn cache() -> Result<std::sync::MutexGuard<'static, Option<Cache>>> {
    CACHE.lock().map_err(|_| rt("kernel cache", "poisoned"))
}

/// Keep compiled modules in `dir` (created if missing), or stop with `None`. Modules this process
/// already loaded stay loaded.
pub fn set_dir(dir: Option<&Path>) -> Result<()> {
    if let Some(d) = dir {
        if !d.is_absolute() {
            return Err(Error::Value(format!(
                "the kernel cache directory must be absolute, got {}",
                d.display()
            )));
        }
        std::fs::create_dir_all(d).map_err(|e| {
            Error::Io(format!(
                "cannot create the kernel cache {}: {e}",
                d.display()
            ))
        })?;
    }
    *cache()? = dir.map(|d| Cache {
        dir: d.to_path_buf(),
        read: 0,
        compiled: 0,
    });
    Ok(())
}

/// `("kernel_cache", "off" | "<dir> (<n> read, <n> compiled)")`.
pub fn provenance() -> Result<(&'static str, String)> {
    let text = cache()?.as_ref().map_or_else(
        || "off".to_owned(),
        |c| {
            let (r, n) = (c.read, c.compiled);
            format!("{} ({r} read, {n} compiled)", c.dir.display())
        },
    );
    Ok(("kernel_cache", text))
}

/// The cubin of `m` for `arch`: from the cache when one is set, else compiled.
pub(super) fn cubin(l: &Libs, m: &Module, arch: (i32, i32), flags: &[&CStr]) -> Result<Vec<u8>> {
    let mut c = cache()?;
    let Some(c) = c.as_mut() else {
        return compile(&l.nvrtc, m, arch, flags);
    };
    let (bin, read) = cached(&c.dir, (&l.nvrtc, &nvrtc_id(l)?), m, arch, flags)?;
    c.read += usize::from(read);
    c.compiled += usize::from(!read);
    Ok(bin)
}

/// NVRTC's version with its library's size: patch releases share `major.minor`.
fn nvrtc_id(l: &Libs) -> Result<String> {
    let meta = std::fs::metadata(&l.nvrtc_path).map_err(|e| rt("nvrtc size", e))?;
    let (major, minor) = l.nvrtc_version;
    Ok(format!("{major}.{minor} {}", meta.len()))
}

/// The cubin and whether it was read from `dir`.
pub(crate) fn cached(
    dir: &Path,
    (f, id): (&Nvrtc, &str),
    m: &Module,
    arch: (i32, i32),
    flags: &[&CStr],
) -> Result<(Vec<u8>, bool)> {
    let path = dir.join(file_name(id, m, arch, flags));
    match std::fs::read(&path) {
        Ok(mut bytes) => {
            if let Some((digest, bin)) = bytes.split_at_checked(DIGEST)
                && sha256_hex(bin).as_bytes() == digest
            {
                return Ok((bytes.split_off(DIGEST), true));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => {
            return Err(Error::Io(format!(
                "cannot read the kernel cache file {}: {e}",
                path.display()
            )));
        }
    }
    let bin = compile(f, m, arch, flags)?;
    publish(&path, |w| {
        (w.write_all(sha256_hex(&bin).as_bytes()))
            .and_then(|()| w.write_all(&bin))
            .map_err(|e| Error::Io(format!("cannot write {}: {e}", path.display())))
    })?;
    Ok((bin, false))
}

fn file_name(id: &str, m: &Module, arch: (i32, i32), flags: &[&CStr]) -> String {
    let sm = format!("sm_{}{}", arch.0, arch.1);
    let mut key = format!("nvrtc {id}\n{sm}\n{}\n", m.name);
    for f in flags {
        key.push_str(&f.to_string_lossy());
        key.push('\n');
    }
    key.push_str(m.source);
    format!("{}.{sm}.{}.cubin", m.name, sha256_hex(key.as_bytes()))
}
