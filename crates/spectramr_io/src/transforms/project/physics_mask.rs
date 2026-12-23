//! `PhysicsInformedMasking.apply_transform` (`data/transforms/tio_physics.py:178`): the
//! Re/Im-interleaved k-space of [`acquired_source`] (none: a no-op) multiplied by the [`LoaderMask`]
//! of its `(n1, n2)` plane, broadcast over coils and `D`.
//!
//! Writes, in the owner's order: `realised_acceleration` (a 0-d float32 tensor), `input` and
//! `measured_kspace` (scalar images with the k-space's affine, one shared read-only buffer),
//! `target` (the k-space itself when absent; a complex `target` re-interleaved as `(2C, ...)`),
//! `mask`, a float32 label map `(1, n1, n2, D)`, and on an item with its own measurement the key
//! masked (`mask_source_key`). The product is torch's complex-by-real one,
//! `(re m - im 0, im m + re 0)`, so signed zeros are the owner's. The owner's sparsity check only
//! logs, and is not reproduced. The `equispaced` pattern reads the item's acquired lines first
//! (non-zero in some coil or slice, `project::acquired`) and samples none outside them; an item
//! whose lines cannot carry it raises ([`LineFault`]). Peak memory: the masked k-space, a copy of the k-space when
//! `target` is absent (else the re-interleaved complex `target`), and the mask.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elementwise::mul_real;
use super::super::super::masks::lattice::{self, LineFault, acquired_window};
use super::super::super::masks::loader;
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::image::{Domain, Kind};
use super::super::super::sample::layout::channel_stacked_array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageCtx, image_like};
use super::acquired::{file_id, item_lines};
use super::acquired_source::{SOURCE_KEY, acquired_source};
use super::loader_mask::{Built, LoaderMask};
use num_complex::Complex;
use std::sync::Arc;

pub const NAME: &str = "PhysicsInformedMasking";

/// The owner's `(n1, n2)` mask, replayed as `mask`, replaces the native one.
pub struct PhysicsMasking {
    pub mask: Arc<LoaderMask>,
}

fn masked<T: Real + PlaneElem>(x: &Array<'_>, m: &[f32]) -> Result<Array<'static>> {
    let sh = x.shape();
    let plane = m.len();
    let d = sh[3];
    let v = x.view::<T>()?;
    let mut out = vec![T::ZERO; v.len()];
    let block = plane * d;
    for c in 0..sh[0] / 2 {
        let (re, im) = (2 * c * block, (2 * c + 1) * block);
        for (q, &mq) in m.iter().enumerate() {
            let mt = T::from_f64(f64::from(mq));
            for k in q * d..(q + 1) * d {
                let z = mul_real(Complex::new(v[re + k], v[im + k]), mt);
                (out[re + k], out[im + k]) = (z.re, z.im);
            }
        }
    }
    Array::owned(sh, out)
}

/// The host's refusal of an odd channel count.
pub(crate) fn odd_channels(c: usize) -> Error {
    Error::Value(format!(
        "K-Space channels must be even for Re/Im pairs. Got {c}. This suggests coil count \
         mismatch or wrong data format."
    ))
}

/// The host's refusal of a k-space that is not real floats.
pub(crate) fn not_real(sh: &[usize], d: DType) -> Error {
    Error::Value(format!(
        "Failed to convert to complex format. Input shape {sh:?}, expected a real Re/Im-interleaved \
         float tensor, not {}",
        d.name()
    ))
}

/// The host's refusal of an item whose acquired lines cannot carry the lattice.
pub(crate) fn line_fault(id: &str, f: LineFault) -> String {
    format!("{id}: {}.", f.text())
}

impl PhysicsMasking {
    /// The native mask of the k-space `x`.
    fn built(&self, x: &Array<'_>, id: &dyn Fn() -> String) -> Result<Arc<Built>> {
        let sh = x.shape();
        let (m, n1, n2) = (&self.mask, sh[1], sh[2]);
        if !m.pattern.follows_acquired_lines() {
            return m.get(n1, n2);
        }
        let dims = [sh[0], n1, n2, sh[3]];
        let on = match x.dtype() {
            DType::F32 => item_lines(x.view::<f32>()?, dims, m.rows),
            DType::F64 => item_lines(x.view::<f64>()?, dims, m.rows),
            d => return Err(not_real(sh, d)),
        };
        let band = loader::band(on.len(), m.center_fraction);
        let lines = lattice::lines(on.len(), band.clone(), m.acceleration)?;
        let window =
            acquired_window(&on, &band, &lines).map_err(|f| Error::Value(line_fault(&id(), f)))?;
        m.within(n1, n2, window)
    }
}

/// A complex `(C, ...)` image as `(2C, ...)`, Re then Im per coil.
fn interleaved<T: Real + PlaneElem>(x: &Array<'_>) -> Result<Array<'static>>
where
    Complex<T>: PlaneElem,
{
    channel_stacked_array(x.view::<Complex<T>>()?, x.shape())
}

impl Stage for PhysicsMasking {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let Some(source) = acquired_source(NAME, |k| s.contains(k))? else {
            return Ok(());
        };
        let makes_target = source.makes_target(NAME)?;
        let img = s.image(source.key)?;
        let x = img.data();
        let sh = x.shape().to_vec();
        if !sh[0].is_multiple_of(2) {
            return Err(odd_channels(sh[0]));
        }
        let (n1, n2) = (sh[1], sh[2]);
        let given = ctx.replayed_as::<Vec<f32>>(NAME, "mask", 0)?;
        let built = match &given {
            Some(_) => self.mask.get(n1, n2)?,
            None => self.built(x, &|| file_id(s))?,
        };
        let m: &[f32] = match &given {
            Some(g) if g.len() == n1 * n2 => g,
            Some(g) => return Err(Error::Value(format!("a given mask of {} bins", g.len()))),
            None => &built.mask,
        };
        let out = match x.dtype() {
            DType::F32 => masked::<f32>(x, m)?,
            DType::F64 => masked::<f64>(x, m)?,
            d => return Err(not_real(&sh, d)),
        };
        let realised = if given.is_some() {
            let sum: f64 = m.iter().map(|&v| f64::from(v)).sum();
            let (n, other) = if self.mask.rows { (n1, n2) } else { (n2, n1) };
            n as f64 / (sum / other as f64).max(1.0)
        } else {
            built.realised
        };
        let d = sh[3];
        let label: Vec<f32> = m.iter().flat_map(|&v| std::iter::repeat_n(v, d)).collect();
        let mut out = out;
        out.canonical_nan();
        // One read-only buffer under both keys: a stage that replaces either gives it its own.
        let out = out.into_shared();
        let input = image_like(out.clone(), img, Kind::Scalar)?;
        let measured = image_like(out, img, Kind::Scalar)?;
        let target_new = makes_target
            .then(|| image_like(x.clone().into_owned(), img, Kind::Scalar))
            .transpose()?;
        let mask_img = image_like(Array::owned(&[1, n1, n2, d], label)?, img, Kind::Label)?;
        s.insert_array(
            "realised_acceleration",
            Array::owned(&[], vec![realised as f32])?,
            false,
        );
        s.insert("input".into(), input);
        s.insert("measured_kspace".into(), measured);
        match target_new {
            Some(t) => s.insert("target".into(), t),
            None => {
                let t = s.image("target")?.data();
                let re = match t.dtype() {
                    DType::C64 => Some(interleaved::<f32>(t)?),
                    DType::C128 => Some(interleaved::<f64>(t)?),
                    _ => None,
                };
                if let Some(re) = re {
                    let ti = s.image_mut("target")?;
                    ti.domain = Domain::Image;
                    ti.set_data(re)?;
                }
            }
        }
        s.insert("mask".into(), mask_img);
        if source.own() {
            let key = Meta::Str(source.key.into());
            s.insert(SOURCE_KEY.into(), Entry::Meta(key));
        }
        Ok(())
    }
}
