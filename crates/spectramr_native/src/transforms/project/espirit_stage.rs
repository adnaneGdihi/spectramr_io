//! `ESPIRiTSensitivityTransform` (`data/transforms/espirit_sensitivity.py:84`): coil maps
//! `sensitivity_complex` `(C, H, W, D)` and their magnitude `sensitivity`, estimated per slice
//! by `coils::espirit::espirit_threads` from the first present `keys` k-space (complex, or Re/Im
//! interleaved), with the source's affine; stamps `espirit_calibration_source` and the float32
//! `espirit_acs_sampled_fraction` of the centre `acs_size` window.
//!
//! Published maps (`coil_maps_source` set and `sensitivity_complex` present) are only checked:
//! the calibration tag and the shape, with the owner's messages raised as `ValueError` (the
//! owner's `CoilMapMismatchError` subclasses it). The owner's two ACS refusals are checked first,
//! with its messages. The estimate runs in complex64 (a complex128 source is narrowed and its
//! maps widened back), defaults `sigma_threshold` 0.02, `phase_ref_coil` 0.
//!
//! [`MapCache`] is the owner's per-instance `_cache`: maps kept while their bytes fit the budget,
//! keyed by the identity entries, the source, shape, dtype and the ACS bytes themselves (the
//! owner keys a blake2b digest of them). Peak memory: one complex64 copy of the source and maps.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::permute::permute_threads;
use super::super::super::sample::array::Array;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use num_complex::{Complex, Complex32};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub(super) const IDENTITY: [&str; 3] = ["source_path", "file_id", "slice_index"];
/// Identity, source, shape, dtype name and the ACS bytes.
pub(super) type Key = (String, String, Vec<usize>, String, Vec<u8>);

/// The maps by key and the bytes they hold.
type Held = (HashMap<Key, Arc<Array<'static>>>, usize);

pub struct MapCache {
    pub budget: usize,
    held: Mutex<Held>,
}

impl MapCache {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            held: Mutex::new((HashMap::new(), 0)),
        }
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Held>> {
        self.held
            .lock()
            .map_err(|_| Error::Runtime("the ESPIRiT map cache was poisoned".into()))
    }

    pub fn held_count(&self) -> Result<usize> {
        Ok(self.lock()?.0.len())
    }

    pub(super) fn get(&self, k: &Key) -> Result<Option<Arc<Array<'static>>>> {
        Ok(self.lock()?.0.get(k).cloned())
    }

    pub(super) fn store(&self, k: Key, maps: Array<'static>) -> Result<()> {
        let mut g = self.lock()?;
        if g.1 + maps.nbytes() <= self.budget {
            g.1 += maps.nbytes();
            g.0.insert(k, Arc::new(maps));
        }
        Ok(())
    }
}

pub struct EspiritSensitivity {
    pub acs_size: usize,
    pub kernel_size: usize,
    pub eigen_threshold: f64,
    pub keys: Vec<String>,
    pub strict: bool,
    pub cache: Option<Arc<MapCache>>,
}

/// Python's `str(value)` of a scalar entry (`"None"` when absent).
pub(super) fn py_str(e: Option<&Entry<'_>>) -> String {
    match e {
        None | Some(Entry::Meta(Meta::None)) => "None".into(),
        Some(Entry::Meta(Meta::Str(v))) => v.clone(),
        Some(Entry::Meta(Meta::Int(v))) => v.to_string(),
        Some(Entry::Meta(Meta::Float(v))) => pyrepr::float(*v),
        Some(Entry::Meta(Meta::Bool(v))) => (if *v { "True" } else { "False" }).into(),
        Some(Entry::Array { data, .. }) => {
            format!("T{:?}{:?}{:?}", data.dtype(), data.shape(), data.bytes())
        }
        Some(_) => "<entry>".into(),
    }
}

fn shape_repr(sh: &[usize]) -> String {
    pyrepr::tuple(&sh.iter().map(|&v| v as f64).collect::<Vec<_>>(), true)
}

impl EspiritSensitivity {
    fn declared(&self) -> String {
        format!(
            "acs_size={};kernel_size={};eigen_threshold={}",
            self.acs_size,
            self.kernel_size,
            pyrepr::float(self.eigen_threshold)
        )
    }

    pub(super) fn check_published(&self, s: &Subject<'_>) -> Result<()> {
        let declared = self.declared();
        let stamped = s.get("coil_maps_calibration");
        if !matches!(stamped, Some(Entry::Meta(Meta::Str(t))) if *t == declared) {
            return Err(Error::Value(format!(
                "espirit_sensitivity declares {declared} but the loader's maps ({}) were \
                 estimated with {}. Align the transform's kwargs with the precompute, or re-run it.",
                py_str(s.get("coil_maps_source")),
                py_str(stamped)
            )));
        }
        let maps = s.image("sensitivity_complex")?.data().shape().to_vec();
        if let Some(k) = self.keys.iter().find(|k| s.contains(k)) {
            let x = s.image(k)?.data();
            let sh = x.shape();
            let coils = if x.dtype().is_complex() {
                sh[0]
            } else {
                sh[0] / 2
            };
            if [&[coils][..], &sh[1..]].concat() != maps {
                return Err(Error::Value(format!(
                    "published maps {} do not describe the k-space {} (coil count or matrix size).",
                    shape_repr(&maps),
                    shape_repr(sh)
                )));
            }
        }
        Ok(())
    }

    /// `(D, C, H, W)` complex64 slices of `x` and the source dtype's complex width.
    pub(super) fn slices(x: &Array<'_>, t: usize) -> Result<(Vec<Complex32>, usize, bool)> {
        let sh = x.shape();
        let (z, c, wide): (Vec<Complex32>, usize, bool) = match x.dtype() {
            DType::C64 => (x.view::<Complex32>()?.to_vec(), sh[0], false),
            DType::C128 => {
                let v = x.view::<Complex<f64>>()?;
                (
                    v.iter()
                        .map(|z| Complex32::new(z.re as f32, z.im as f32))
                        .collect(),
                    sh[0],
                    true,
                )
            }
            DType::F32 | DType::F64 if !sh[0].is_multiple_of(2) => {
                return Err(Error::Value(format!(
                    "espirit_sensitivity needs complex or real/imag-interleaved coil k-space, got \
                     {} channels. An odd count means the coils were already combined, and ESPIRiT \
                     has no array left to calibrate.",
                    sh[0]
                )));
            }
            DType::F32 | DType::F64 => {
                let v: Vec<f32> = match x.dtype() {
                    DType::F32 => x.view::<f32>()?.to_vec(),
                    _ => x.view::<f64>()?.iter().map(|&v| v as f32).collect(),
                };
                let block = v.len() / sh[0];
                let z = (v.chunks_exact(2 * block.max(1)))
                    .flat_map(|p| (0..block).map(move |q| Complex32::new(p[q], p[block + q])))
                    .collect();
                (z, sh[0] / 2, x.dtype() == DType::F64)
            }
            d => {
                return Err(Error::Type(format!(
                    "espirit_sensitivity reads complex or float k-space, not {}",
                    d.name()
                )));
            }
        };
        let mut out = z.clone();
        permute_threads(&z, &[c, sh[1], sh[2], sh[3]], &[3, 0, 1, 2], &mut out, t)?;
        Ok((out, c, wide))
    }
}
