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
use super::super::super::core::refusal::Refusal;
use super::super::super::kernels::bloch::{normalize, synthesize};
use super::super::super::rng::{DrawId, Item, Stream};
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::stage::{Stage, StageCtx, StageSpec};
use super::lesion_tissue::{Tissue, crude, sequence};
use super::marker::maybe_int;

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

const OP: &str = "SyntheticLesionTransform";
/// A replayed lesion row: `(frac_z, frac_y, frac_x, radius, amplitude)`.
const ROW: usize = 5;

impl StageSpec for SyntheticLesion {
    const SPEC: Spec = Spec {
        name: OP,
        options: &[
            Opt::required("d_rho", Ty::Number),
            Opt::required("d_t1", Ty::Number),
            Opt::required("d_t2", Ty::Number),
            Opt::required("n_lesions", Ty::Int),
            Opt::required("radius_voxels", Ty::Any),
            Opt::required("intensity_jitter", Ty::Number),
            Opt::required("keys", Ty::Texts),
            Opt::required("require_tissue_params", Ty::Bool),
            Opt::required("seed", Ty::Maybe(&Ty::Int)),
            Opt::required("run_seed", Ty::Maybe(&Ty::Int)),
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(SyntheticLesion {
            shifts: [a.number("d_rho")?, a.number("d_t1")?, a.number("d_t2")?],
            n_lesions: usize::try_from(a.int("n_lesions")?)
                .map_err(|_| a.wrong_value("n_lesions"))?,
            radius_voxels: a.range("radius_voxels")?,
            intensity_jitter: a.number("intensity_jitter")?,
            keys: a.texts("keys")?.into_iter().map(str::to_owned).collect(),
            require_tissue_params: a.flag("require_tissue_params")?,
            seed: maybe_int(a, "seed")?,
            run_seed: maybe_int(a, "run_seed")?,
        })
    }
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
            Some(v) => DrawId::Lesion.stream(Item::Int(i128::from(v)))?,
            None => {
                // The owner's file_id refusal comes first, then the scope check.
                let st = StageCtx::per_sample_stream(s, "synthetic_lesion", self.run_seed, None)?;
                ctx.open("synthetic_lesion")?;
                st
            }
        };
        self.draw_lesions(&stream, ref_shape, voxels)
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
    fn add_blobs(&self, t: &mut Tissue, shape: [usize; 3], lesions: &[Lesion], scale: f64) {
        let [x, y, zn] = shape;
        for l in lesions {
            let [c0, c1, c2, den, _] = Self::blob_terms(l, shape, scale);
            let centre = [c0, c1, c2];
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
