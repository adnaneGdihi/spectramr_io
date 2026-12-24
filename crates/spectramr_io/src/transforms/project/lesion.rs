//! `SyntheticLesionTransform` (`data/transforms/synthetic_lesion.py:77`): inserts `n_lesions`
//! Gaussian blobs into `(rho, T1, T2)` of each eligible key (one channel) and re-synthesises the
//! signal with the closed-form Bloch equations (`kernels::bloch`), normalised over the volume.
//! The draws (centre, radius, amplitude) are one set per subject, shared by every key. The
//! tissue is the crude table (`lesion_tissue::crude`); a subject `tissue_params` raises, since
//! that input is not ported.
//!
//! Equivalence: the blob and tissue sums run in float32 as the owner's, the exponentials are libm
//! (SLEEF in torch), so the output is allclose at `1e-5` relative. A float64 input is computed in
//! float32 and cast back (the owner computes it in float64): a further `1e-7` relative. The draws
//! are the owner's torch generator's in distribution only (a Philox stream off the counter); the
//! owner's `(frac_z, frac_y, frac_x, radius, amplitude)` per lesion replays as
//! `SyntheticLesionTransform.lesions` for parity. Built from the shell's `_plane_options`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::super::kernels::bloch::{normalize, synthesize_threads};
use super::super::super::rng::{DrawId, Item, Stream};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{ItemDesc, Planned, Published, Stage, StageCtx};
use super::lesion_tissue::{Tissue, crude, sequence};

/// One lesion: centre as a fraction of the reference shape, radius (voxels), amplitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lesion {
    pub frac: [f64; 3],
    pub radius: f64,
    pub amp: f64,
}

pub struct SyntheticLesion {
    /// `(d_rho, d_t1, d_t2)` of the lesion type.
    pub shifts: [f64; 3],
    pub n_lesions: usize,
    pub radius_voxels: (f64, f64),
    pub intensity_jitter: f64,
    pub keys: Vec<String>,
    pub require_tissue_params: bool,
    pub seed: Option<i64>,
    pub run_seed: Option<i64>,
}

pub(super) const OP: &str = "SyntheticLesionTransform";
/// The subject entries that change what the host computes and that no device call reads.
pub const LESION_INPUTS: [&str; 3] = ["brain_mask", "acquisition_params", "tissue_params"];
/// A replayed lesion row: `(frac_z, frac_y, frac_x, radius, amplitude)`.
const ROW: usize = 5;

/// The four uniforms a lesion draws (three centre axes, radius) and its normal (amplitude).
const UNIFORMS_PER_LESION: usize = 4;

/// `plane` values of an array as float32, the dtypes the stage computes in.
fn values(a: &Array<'_>, what: &str) -> Result<Vec<f32>> {
    match a.dtype() {
        DType::F32 => Ok(a.view::<f32>()?.to_vec()),
        DType::F64 => Ok(a.view::<f64>()?.iter().map(|&v| v as f32).collect()),
        dt => Err(Error::Type(format!(
            "synthetic_lesion needs a real float {what}, not torch.{}",
            dt.name()
        ))),
    }
}

impl SyntheticLesion {
    fn lesions(
        &self,
        s: &Subject<'_>,
        ctx: &mut StageCtx,
        ref_shape: [usize; 3],
        voxels: &[[usize; 3]],
    ) -> Result<Vec<Lesion>> {
        if let Some(g) = ctx.replayed_as::<Vec<f64>>(OP, "lesions", 0)? {
            if g.len() != ROW * self.n_lesions {
                return Err(Error::Value(format!(
                    "{} replayed lesion values for {} lesions of {ROW}",
                    g.len(),
                    self.n_lesions
                )));
            }
            let row = |r: &[f64; ROW]| Lesion {
                frac: [r[0], r[1], r[2]],
                radius: r[3],
                amp: r[4],
            };
            return Ok(g.as_chunks::<ROW>().0.iter().map(row).collect());
        }
        let stream = match self.seed {
            Some(_) => self.item_stream((None, None))?,
            None => {
                // The owner's file_id refusal comes first, then the scope check.
                let st = StageCtx::per_sample_stream(s, "synthetic_lesion", self.run_seed, None)?;
                ctx.open("synthetic_lesion")?;
                st
            }
        };
        self.draw_lesions(&stream, ref_shape, voxels)
    }

    /// An item's stream from its `(file_id, slice_index)` host values: `seed`'s when it is set.
    pub(crate) fn item_stream(
        &self,
        (file_id, slice): (Option<&Meta>, Option<&Meta>),
    ) -> Result<Stream> {
        match self.seed {
            Some(v) => DrawId::Lesion.stream(Item::Int(i128::from(v))),
            None => StageCtx::per_sample_stream_of(
                file_id,
                slice,
                "synthetic_lesion",
                self.run_seed,
                None,
            ),
        }
    }

    /// The lesions drawn from `stream`: per lesion four uniforms (centre, radius) and a normal.
    pub(crate) fn draw_lesions(
        &self,
        stream: &Stream,
        ref_shape: [usize; 3],
        voxels: &[[usize; 3]],
    ) -> Result<Vec<Lesion>> {
        let n = self.n_lesions;
        let mut u = vec![0f64; UNIFORMS_PER_LESION * n];
        stream.fill_uniform_f64(0, &mut u)?;
        let mut z = vec![0f64; n];
        stream.fill_normal_f64(0, &mut z)?;
        let (r0, r1) = self.radius_voxels;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let b = &u[UNIFORMS_PER_LESION * i..UNIFORMS_PER_LESION * (i + 1)];
            let frac = if voxels.is_empty() {
                let mut f = [0f64; 3];
                for d in 0..3 {
                    let c = ((b[d] * ref_shape[d] as f64) as usize).min(ref_shape[d] - 1);
                    f[d] = c as f64 / (ref_shape[d] - 1).max(1) as f64;
                }
                f
            } else {
                let idx = ((b[0] * voxels.len() as f64) as usize).min(voxels.len() - 1);
                let c = voxels[idx];
                let mut f = [0f64; 3];
                for d in 0..3 {
                    f[d] = c[d] as f64 / (ref_shape[d] - 1).max(1) as f64;
                }
                f
            };
            let radius = r0 + (r1 - r0) * b[3];
            let amp = if self.intensity_jitter > 0.0 {
                1.0 + self.intensity_jitter * z[i]
            } else {
                1.0
            };
            out.push(Lesion { frac, radius, amp });
        }
        Ok(out)
    }

    /// A lesion's `(centre x, y, z, 2 sigma^2, amplitude)` on a `shape` volume at `scale`.
    pub(crate) fn blob_terms(l: &Lesion, shape: [usize; 3], scale: f64) -> [f64; 5] {
        let c = [0, 1, 2].map(|d| (l.frac[d] * (shape[d] - 1) as f64).round_ties_even());
        let sigma = (l.radius * scale / 2.0).max(1e-3);
        [c[0], c[1], c[2], 2.0 * sigma * sigma, l.amp]
    }

    /// Adds every lesion's blob to `t`, the owner's order: centre, `sigma = max(radius/2, 1e-3)`.
    /// Each blob is evaluated into a scratch field by X planes on `threads`, then added to the
    /// three maps; every voxel sees the same operations in the same order as the serial loop.
    fn add_blobs(
        &self,
        t: &mut Tissue,
        shape: [usize; 3],
        lesions: &[Lesion],
        scale: f64,
        threads: usize,
    ) -> Result<()> {
        let [_, y, zn] = shape;
        let plane = y * zn;
        let mut blob = vec![0f32; t.rho.len()];
        let th = scoped_par::threads_for(std::mem::size_of_val(&blob[..]) * 4, threads);
        for l in lesions {
            let [c0, c1, c2, den, _] = Self::blob_terms(l, shape, scale);
            let centre = [c0, c1, c2];
            // Below this exponent `amp * exp(e)` is under 2^-152, so its float32 is a zero of
            // amp's sign: the exp is skipped there and the sum keeps every bit.
            let cut = -(l.amp.abs().ln() + 151.0 * std::f64::consts::LN_2 + 1.0);
            scoped_par::try_for_each_run(&mut blob, plane, th, |x0, run| -> Result<()> {
                for (dx, xs) in run.chunks_mut(plane).enumerate() {
                    let ix = x0 + dx;
                    for (q, b) in xs.iter_mut().enumerate() {
                        let (iy, iz) = (q / zn, q % zn);
                        let r2 = (ix as f64 - centre[0]).powi(2)
                            + (iy as f64 - centre[1]).powi(2)
                            + (iz as f64 - centre[2]).powi(2);
                        let e = -r2 / den;
                        *b = if e < cut {
                            (l.amp * 0.0) as f32
                        } else {
                            (l.amp * e.exp()) as f32
                        };
                    }
                }
                Ok(())
            })?;
            for (map, shift) in [(&mut t.rho, 0), (&mut t.t1, 1), (&mut t.t2, 2)] {
                let sh = self.shifts[shift] as f32;
                scoped_par::try_for_each_run(map, plane, th, |x0, run| -> Result<()> {
                    let at = x0 * plane;
                    for (m, &b) in run.iter_mut().zip(&blob[at..]) {
                        *m += b * sh;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }
}

impl Stage for SyntheticLesion {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        let one = |k: &&String| item.image(k).is_some_and(|i| i.shape[0] == 1);
        self.keys.iter().filter(one).cloned().collect()
    }

    /// The device draws on each key's own grid, unmasked: other items are refused.
    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        let keys = self.images(item);
        let size = |k: &String| item.image(k).map(|i| i.size());
        let uneven = keys.iter().any(|k| size(k) != size(&keys[0]));
        if uneven || item.image("brain_mask").is_some() {
            return Err(Error::Unsupported(
                "SyntheticLesionTransform on the device takes keys of one shape and no brain_mask"
                    .into(),
            ));
        }
        Ok(Published::default())
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if s.get("tissue_params").is_some() {
            return Err(Error::Value(
                "synthetic_lesion: subject['tissue_params'] is not ported to the native stage; \
                 the crude tissue table is the only tissue input."
                    .into(),
            ));
        }
        let eligible: Vec<String> = self
            .keys
            .iter()
            .filter(|k| s.contains(k) && s.image(k).map(|i| i.num_channels() == 1).unwrap_or(false))
            .cloned()
            .collect();
        if eligible.is_empty() {
            return Ok(());
        }
        let ref_full = s.image(&eligible[0])?.shape();
        let ref_shape = [ref_full[1], ref_full[2], ref_full[3]];
        let mask_vals = match s.get("brain_mask") {
            Some(_) => Some(s.image("brain_mask")?.data().clone()),
            None => None,
        };
        let voxels: Vec<[usize; 3]> = match &mask_vals {
            Some(m) => {
                let mv = values(m, "brain_mask")?;
                let mshape = s.image("brain_mask")?.spatial_shape();
                if mshape == ref_shape {
                    let (y, zn) = (ref_shape[1], ref_shape[2]);
                    (0..mv.len())
                        .filter(|&q| mv[q] > 0.5)
                        .map(|q| [q / (y * zn), (q / zn) % y, q % zn])
                        .collect()
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };
        let lesions = self.lesions(s, ctx, ref_shape, &voxels)?;
        let acq = match s.get("acquisition_params") {
            Some(Entry::Meta(m)) => Some(m.clone()),
            None => None,
            Some(_) => {
                return Err(Error::Type(
                    "acquisition_params must be metadata, not an image".into(),
                ));
            }
        };
        let (contrast, seq) = sequence(acq.as_ref())?;
        let mask_f = match &mask_vals {
            Some(m) => Some(values(m, "brain_mask")?),
            None => None,
        };
        let keys = eligible;
        for key in keys {
            let img = s.image(&key)?;
            let arr = img.data();
            let sh = arr.shape().to_vec();
            let dtype = arr.dtype();
            let mag = values(arr, &key)?;
            let spatial = [sh[1], sh[2], sh[3]];
            let scale = spatial[0] as f64 / ref_shape[0] as f64;
            let mut t = crude(&mag, mask_f.as_deref())?;
            self.add_blobs(&mut t, spatial, &lesions, scale, ctx.threads)?;
            let mut out = vec![0f32; mag.len()];
            synthesize_threads(contrast, &t.rho, &t.t1, &t.t2, &seq, &mut out, ctx.threads)?;
            normalize(&mut out);
            let new = match dtype {
                DType::F32 => Array::owned(&sh, out)?,
                DType::F64 => {
                    Array::owned(&sh, out.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>())?
                }
                dt => {
                    return Err(Error::Type(format!(
                        "synthetic_lesion needs a real float {key}, not torch.{}",
                        dt.name()
                    )));
                }
            };
            s.image_mut(&key)?.set_data(new)?;
        }
        Ok(())
    }
}
