//! The opt-in disk layer of the ESPIRiT map cache ([`super::espirit_stage::MapCache`]): one file
//! per estimate under a caller-named directory, for map sets too large for memory.
//!
//! A file is named by the blake2b-256 of everything the estimate reads: the format and estimator
//! versions, the recipe, the kernel backend, the source, shape and dtype, and the ACS bytes. The
//! identity entries of the cache key are left out: `EspiritSensitivity::estimate` never sees them,
//! so two scans with equal calibration data share one file and the same maps.
//!
//! Layout, little-endian: magic (8), format version (u32), dtype name (12, zero-padded), digest
//! (32), shape (4 x u64), blake2b-256 of the payload's length and bytes (32), then the maps `(C, H, W, D)`. A read
//! checks all of it and the file length; anything else is a miss, counted in `rejected`, and the
//! new estimate replaces the file. Files are renamed into place, so threads, forks and jobs may
//! share a directory. Nothing is evicted: a complex64 slice takes 8 x C x H x W bytes, a
//! complex128 one twice that. The state is atomic, with no lock a forked child could inherit held.
//! Peak memory: the maps read.

use super::super::super::coils::espirit::Espirit;
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::publish::{publish_checked, put, temp_sibling};
use super::super::super::kernels::backend;
use super::super::super::sample::array::Array;
use super::espirit_stage::Key;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const MAGIC: &[u8; 8] = b"SIOCMAPS";
pub(super) const FORMAT: u32 = 1;
/// Raised whenever a change to the estimator moves the bits of its maps, so files an older one
/// wrote are not served; `tests_espirit_disk.rs` pins the bits with this number.
pub(super) const ESTIMATE_VERSION: u32 = 1;
/// The header without the payload's checksum, which is only known once the maps are.
const FIXED: usize = 8 + 4 + 12 + 32 + 4 * 8;
pub(super) const HEADER: usize = FIXED + 32;

/// blake2b-256 of `parts`, each preceded by its length so no two part lists collide.
fn digest(parts: &[&[u8]]) -> blake2b_simd::Hash {
    let mut s = blake2b_simd::Params::new().hash_length(32).to_state();
    for p in parts {
        s.update(&(p.len() as u64).to_le_bytes()).update(p);
    }
    s.finalize()
}

/// Where the maps of one key are kept and what the file must declare.
pub(super) struct Slot {
    file: String,
    fixed: [u8; FIXED],
    shape: [usize; 4],
    dtype: DType,
}

impl Slot {
    /// The slot of the maps `(shape, dtype)` that `e` and `acs_size` estimate from `key`.
    pub(super) fn new(
        (_identity, source, from, from_dtype, acs): &Key,
        acs_size: usize,
        e: &Espirit,
        (shape, dtype): ([usize; 4], DType),
    ) -> Result<Self> {
        // Exhaustive, so a new setting of the estimator cannot be left out of the name.
        let Espirit {
            kernel_size,
            sigma_threshold,
            eigen_threshold,
            phase_ref_coil,
            max_n_keep,
        } = e;
        let recipe = format!(
            "{FORMAT} {ESTIMATE_VERSION} {acs_size} {kernel_size} {:x} {:x} {phase_ref_coil} \
             {max_n_keep:?} {}",
            sigma_threshold.to_bits(),
            eigen_threshold.to_bits(),
            backend::bits_id()?
        );
        let name = digest(&[
            recipe.as_bytes(),
            source.as_bytes(),
            format!("{from:?}").as_bytes(),
            from_dtype.as_bytes(),
            acs,
        ]);
        let mut kind = [0u8; 12];
        kind[..dtype.name().len()].copy_from_slice(dtype.name().as_bytes());
        let mut head = [&MAGIC[..], &FORMAT.to_le_bytes(), &kind, name.as_bytes()].concat();
        head.extend(shape.iter().flat_map(|&n| (n as u64).to_le_bytes()));
        let mut fixed = [0; FIXED];
        fixed.copy_from_slice(&head);
        let hex = name.to_hex();
        Ok(Slot {
            // 256 subdirectories: a full set is tens of thousands of files.
            file: format!("{}/{hex}.maps", &hex[..2]),
            fixed,
            shape,
            dtype,
        })
    }
}

/// What this process did since the cache was built (a forked child counts on its own copy).
#[derive(Default)]
pub struct Counts {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    /// Misses whose file was there but unreadable, short, corrupt or another's.
    pub rejected: AtomicU64,
    pub writes: AtomicU64,
    pub write_failed: AtomicU64,
    /// Bytes of the files written.
    pub bytes: AtomicU64,
}

pub struct Disk {
    dir: PathBuf,
    pub counts: Counts,
    /// The first failed write; once set, nothing more is written.
    pub write_error: OnceLock<String>,
    warned: AtomicBool,
}

impl Disk {
    /// The layer on `dir`, created when missing; a directory that cannot be written raises here.
    pub fn new(dir: &Path) -> Result<Self> {
        if !dir.is_absolute() {
            return Err(Error::Value(format!(
                "espirit_sensitivity cache_dir must be an absolute path, got {:?}.",
                dir.display().to_string()
            )));
        }
        let probe = temp_sibling(&dir.join("probe"))?;
        std::fs::create_dir_all(dir)
            .and_then(|()| {
                let wrote = std::fs::write(&probe, MAGIC);
                let removed = std::fs::remove_file(&probe);
                wrote.and(removed)
            })
            .map_err(|e| {
                Error::Io(format!(
                    "espirit_sensitivity cannot write to cache_dir {}: {e}",
                    dir.display()
                ))
            })?;
        Ok(Self {
            dir: dir.to_path_buf(),
            counts: Counts::default(),
            write_error: OnceLock::new(),
            warned: AtomicBool::new(false),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The warning that writes have stopped, once per cache.
    pub(super) fn write_warning(&self) -> Option<String> {
        let error = self.write_error.get()?;
        (!self.warned.swap(true, Relaxed)).then(|| {
            format!(
                "espirit_sensitivity keeps no more maps in {}, so new slices are estimated on \
                 every visit: {error}",
                self.dir.display()
            )
        })
    }

    /// The maps of `slot`, or None: no file, or one that is not exactly those maps.
    pub(super) fn read(&self, slot: &Slot) -> Result<Option<Array<'static>>> {
        let found = match File::open(self.dir.join(&slot.file)) {
            Ok(f) => {
                let maps = checked(f, slot)?;
                self.counts
                    .rejected
                    .fetch_add(u64::from(maps.is_none()), Relaxed);
                maps
            }
            Err(e) => {
                let there = e.kind() != ErrorKind::NotFound;
                self.counts.rejected.fetch_add(u64::from(there), Relaxed);
                None
            }
        };
        let tally = match found {
            Some(_) => &self.counts.hits,
            None => &self.counts.misses,
        };
        tally.fetch_add(1, Relaxed);
        Ok(found)
    }

    /// Keeps `maps` for `slot`. A failed write stops later ones and is warned of, not raised: the caller has its maps, and a full disk must not end a training run.
    pub(super) fn write(&self, slot: &Slot, maps: &Array<'_>) {
        if self.write_error.get().is_some() {
            return;
        }
        let path = self.dir.join(&slot.file);
        let payload = maps.bytes();
        let sum = digest(&[payload]);
        let wrote = publish_checked(&path, |w| {
            let what = path.display().to_string();
            put(w, &slot.fixed, &what)?;
            put(w, sum.as_bytes(), &what)?;
            put(w, payload, &what)
        });
        match wrote {
            Ok(()) => {
                self.counts.writes.fetch_add(1, Relaxed);
                let n = HEADER + payload.len();
                self.counts.bytes.fetch_add(n as u64, Relaxed);
            }
            Err(e) => {
                self.counts.write_failed.fetch_add(1, Relaxed);
                let _ = self.write_error.set(e.to_string());
            }
        }
    }
}

/// The maps in `f` when its length, header and checksum are those of `slot`; an unreadable file is
/// None, and only a failed allocation is an error.
fn checked(mut f: File, slot: &Slot) -> Result<Option<Array<'static>>> {
    let mut maps = Array::zeros_of(slot.dtype, &slot.shape)?;
    let mut head = [0u8; HEADER];
    let len = (HEADER + maps.nbytes()) as u64;
    if !f.metadata().is_ok_and(|m| m.is_file() && m.len() == len)
        || f.read_exact(&mut head).is_err()
        || head[..FIXED] != slot.fixed
        || f.read_exact(maps.bytes_mut()?).is_err()
        || head[FIXED..] != *digest(&[maps.bytes()]).as_bytes()
    {
        return Ok(None);
    }
    Ok(Some(maps))
}
