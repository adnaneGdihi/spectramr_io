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
//! are the owner's torch generator's in distribution only (a Philox stream); `given` injects
//! `(frac_z, frac_y, frac_x, radius, amplitude)` per lesion for parity.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::bloch::{normalize, synthesize};
use super::super::super::rng::{Item, Stream, derive_seed};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx};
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
    /// The owner's draws (parity), one per lesion.
    pub given: Option<Vec<Lesion>>,
}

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
        ctx: &StageCtx,
        ref_shape: [usize; 3],
        voxels: &[[usize; 3]],
    ) -> Result<Vec<Lesion>> {
        if let Some(g) = &self.given {
            return Ok(g.clone());
        }
        let stream = match self.seed {
            Some(v) => Stream::from_seed(derive_seed(
                Item::Int(i128::from(v)),
                "synthetic_lesion",
                &[],
            )?),
            None => {
                // The owner's file_id refusal comes first, then the scope check.
                let st = StageCtx::per_sample_stream(s, "synthetic_lesion", self.run_seed, None)?;
                ctx.open("synthetic_lesion")?;
                st
            }
        };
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

    /// Adds every lesion's blob to `t`, the owner's order: centre, `sigma = max(radius/2, 1e-3)`.
    fn add_blobs(&self, t: &mut Tissue, shape: [usize; 3], lesions: &[Lesion], scale: f64) {
        let [x, y, zn] = shape;
        for l in lesions {
            let centre = [0, 1, 2].map(|d| {
                let n = shape[d];
                (l.frac[d] * (n - 1) as f64).round_ties_even()
            });
            let sigma = (l.radius * scale / 2.0).max(1e-3);
            let den = 2.0 * sigma * sigma;
            for ix in 0..x {
                for iy in 0..y {
                    for iz in 0..zn {
                        let r2 = (ix as f64 - centre[0]).powi(2)
                            + (iy as f64 - centre[1]).powi(2)
                            + (iz as f64 - centre[2]).powi(2);
                        let q = (ix * y + iy) * zn + iz;
                        let blob = (l.amp * (-r2 / den).exp()) as f32;
                        t.rho[q] += blob * self.shifts[0] as f32;
                        t.t1[q] += blob * self.shifts[1] as f32;
                        t.t2[q] += blob * self.shifts[2] as f32;
                    }
                }
            }
        }
    }
}

impl Stage for SyntheticLesion {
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
            self.add_blobs(&mut t, spatial, &lesions, scale);
            let mut out = vec![0f32; mag.len()];
            synthesize(contrast, &t.rho, &t.t1, &t.t2, &seq, &mut out);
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
