//! `FlowSyntheticDataset` (`flow_synthetic_dataset.py`): readout slice `x` of subject `s` of the
//! analytic 4D-flow phantom (`kernels::synth::flow_phantom`) as the owner's `FlowSample` dict:
//! four-point referenced phase encoding (`flow_encoding.referenced_encode`), coil images, centred
//! 2-D FFT over `(H, W)` (`kernels/fft`), complex noise and the subject's k-t mask (`masks::kt`).
//!
//! Seeding is the owner's keying: the shell derives `SeedPlan.stream("flow_synthetic", split, s)`
//! (phantom, then mask) and `(f"{split}.noise", s * X + x)` (noise) at construction and records
//! them per entry, so the data are fixed per (root, split, subject, slice) across passes, as the
//! owner's; the draws come from `rng::Stream` (Philox float32 uniforms and normals) where the
//! owner's come from torch's generator, so values equal the owner's in distribution. Given the
//! owner's draws every key is allclose (float32; `gen_flow_golden.py` measures the error) and the
//! mask is the owner's. Peak memory: the item, about `4 C E T H W` float32 values plus the draws.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::fft::{Dir, fft2c};
use super::super::kernels::synth::flow_phantom::{Phantom, Spec, slice};
use super::super::masks::kt::KtMask;
use super::super::rng::Stream;
use super::super::sample::{Array, Entry as Slot, Meta, Subject};
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use num_complex::Complex;

const ENCODINGS: usize = 4;

/// The owner's draws of one item: phantom uniforms and normals, mask uniforms, noise (re, im).
pub struct Draws {
    pub uniform: Vec<f32>,
    pub normal: Vec<f32>,
    pub mask: Vec<f32>,
    pub noise: Vec<f32>,
}

pub struct Flow {
    pub spec: Spec,
    pub kt: KtMask,
    venc: f64,
    noise_std: f64,
    scheme: String,
    split: String,
}

fn seed(e: &Entry, k: &str) -> Result<i64> {
    match e.meta.iter().find(|(n, _)| n == k) {
        Some((_, Meta::Int(v))) => Ok(*v),
        _ => Err(Error::Value(format!(
            "flow_synthetic entry lacks the int {k}"
        ))),
    }
}

impl Flow {
    fn sizes(&self) -> (usize, usize, usize, usize, usize) {
        let [_, h, w] = self.spec.grid;
        (
            self.spec.coils,
            self.spec.frames,
            h,
            w,
            ENCODINGS * self.spec.frames,
        )
    }

    /// The draws of the subject keyed by `subject_seed` and the slice keyed by `noise_seed`.
    pub fn draws(&self, subject_seed: u64, noise_seed: u64) -> Result<Draws> {
        let (c, _, h, w, frames) = self.sizes();
        let (nu, nz) = self.spec.draws();
        let s = Stream::from_owner_seed(subject_seed);
        let mut d = Draws {
            uniform: vec![0.0; nu],
            normal: vec![0.0; nz],
            mask: vec![0.0; frames * h * w],
            noise: vec![0.0; 2 * c * frames * h * w],
        };
        s.fill_uniform_f32(0, &mut d.uniform)?;
        s.fill_uniform_f32(nu as u64, &mut d.mask)?;
        s.fill_normal_f32(0, &mut d.normal)?;
        Stream::from_owner_seed(noise_seed).fill_normal_f32(0, &mut d.noise)?;
        Ok(d)
    }

    /// The item of slice `x` of `subject` from its draws, keys in the owner's order.
    pub fn assemble(&self, subject: i64, x: usize, d: &Draws) -> Result<Item> {
        let (c, t, h, w, frames) = self.sizes();
        let n = h * w;
        let ph = Phantom::of(&self.spec, &d.uniform, &d.normal);
        let mask = self.kt.mask(frames, &d.mask)?;
        let f = slice(&self.spec, &ph, x);
        let (pi, venc) = (std::f64::consts::PI as f32, self.venc as f32);
        let mut image_ref = vec![Complex::new(0.0f32, 0.0); frames * n];
        for e in 0..ENCODINGS {
            for tt in 0..t {
                for p in 0..n {
                    let (bg, enc) = if e == 0 {
                        (0.0, 0.0)
                    } else {
                        (
                            f.background[(e - 1) * n + p],
                            pi * f.velocity[((e - 1) * t + tt) * n + p] / venc,
                        )
                    };
                    let phase = f.common[p] + bg + enc;
                    let m = f.magnitude[p];
                    image_ref[(e * t + tt) * n + p] =
                        Complex::new(m * phase.cos(), m * phase.sin());
                }
            }
        }
        let mut target = Vec::with_capacity(c * frames * n);
        for k in 0..c {
            let maps = &f.coil_maps[k * n..(k + 1) * n];
            for plane in image_ref.chunks_exact(n) {
                target.extend(plane.iter().zip(maps).map(|(a, b)| b * a));
            }
        }
        fft2c(&mut target, (h, w, 1), Dir::Forward, scoped_par::threads()?)?;
        let s = (self.noise_std / 2f64.sqrt()) as f32;
        let (re, im) = d.noise.split_at(target.len());
        for ((z, a), b) in target.iter_mut().zip(re).zip(im) {
            *z += Complex::new(s * a, s * b);
        }
        let input: Vec<Complex<f32>> = target
            .iter()
            .enumerate()
            .map(|(i, z)| z * mask[i % (frames * n)])
            .collect();
        let lumen: Vec<f32> = f.lumen.iter().map(|&b| f32::from(u8::from(b))).collect();
        let area = (self.spec.voxel[1] * self.spec.voxel[2]) as f32;
        let plane = |at: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; 3 * n];
            if x == at {
                out[..n]
                    .iter_mut()
                    .zip(&lumen)
                    .for_each(|(o, l)| *o = l * area);
            }
            out
        };
        let nx = self.spec.grid[0];
        let fe = ENCODINGS;
        let arr = |shape: &[usize], v: Vec<f32>| {
            Array::owned(shape, v).map(|data| Slot::Array { data, bool: false })
        };
        let carr = |shape: &[usize], v: Vec<Complex<f32>>| {
            Array::owned(shape, v).map(|data| Slot::Array { data, bool: false })
        };
        let static_px: Vec<f32> = f
            .body
            .iter()
            .zip(&f.lumen)
            .map(|(&b, &l)| f32::from(u8::from(b && !l)))
            .collect();
        let entries: Vec<(&str, Slot<'static>)> = vec![
            ("input", carr(&[c, fe, t, h, w], input)?),
            ("target", carr(&[c, fe, t, h, w], target)?),
            ("mask", arr(&[fe, t, h, w], mask)?),
            ("coil_maps", carr(&[c, h, w], f.coil_maps)?),
            ("velocity", arr(&[3, t, h, w], f.velocity)?),
            ("image_ref", carr(&[fe, t, h, w], image_ref)?),
            ("vessel_mask", arr(&[h, w], lumen.clone())?),
            ("static_mask", arr(&[h, w], static_px)?),
            ("inlet_mask", arr(&[3, h, w], plane(nx / 4))?),
            ("outlet_mask", arr(&[3, h, w], plane((3 * nx) / 4))?),
            ("venc", arr(&[3], vec![venc; 3])?),
            (
                "voxel_size_mm",
                arr(&[3], self.spec.voxel.iter().map(|&v| v as f32).collect())?,
            ),
            (
                "encoding_scheme",
                Slot::Meta(Meta::Str(self.scheme.clone())),
            ),
            (
                "subject_id",
                Slot::Meta(Meta::Str(format!("{}-{subject:03}", self.split))),
            ),
            ("slice_index", Slot::Meta(Meta::Int(x as i64))),
            ("n_slices", Slot::Meta(Meta::Int(nx as i64))),
        ];
        let order: Vec<String> = entries.iter().map(|(k, _)| (*k).to_owned()).collect();
        let plain = order[12..].to_vec();
        Ok(Item {
            subject: Subject::fields(
                entries
                    .into_iter()
                    .map(|(k, v)| (k.to_owned(), v))
                    .collect(),
            ),
            links: Vec::new(),
            order,
            plain,
            notes: Vec::new(),
        })
    }
}

impl Family for Flow {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let grid = o.numbers("grid", false)?;
        let voxel = o.numbers("voxel_size_mm", true)?;
        let count = |k: &'static str, min: i64| -> Result<usize> {
            let v = o.int(k)?;
            if v < min {
                return Err(Error::Value(format!(
                    "flow_synthetic option {k}={v} is below {min}"
                )));
            }
            Ok(v as usize)
        };
        if grid.len() != 3
            || grid.iter().any(|&g| g < 1.0)
            || voxel.len() != 3
            || voxel.iter().any(|&v| v.is_nan() || v <= 0.0)
        {
            return Err(Error::Value(format!(
                "flow_synthetic grid {grid:?} needs three positive sizes and voxel_size_mm {voxel:?} three positive mm"
            )));
        }
        let spec = Spec {
            grid: std::array::from_fn(|a| grid[a] as usize),
            voxel: std::array::from_fn(|a| voxel[a]),
            frames: count("frames", 1)?,
            coils: count("coils", 1)?,
            vessels: count("vessels", 1)?,
            peak_velocity: o.float("peak_velocity")?,
            background_order: count("background_order", 0)?,
            background_amplitude: o.float("background_amplitude")?,
        };
        let pattern = o.text("sampling_pattern")?;
        if pattern != "kt_vd_gaussian" {
            return Err(Error::Value(format!(
                "unknown k-t sampling pattern {pattern:?}; known: ['kt_vd_gaussian']"
            )));
        }
        let kt = KtMask {
            grid: [spec.grid[1], spec.grid[2]],
            acceleration: o.float("acceleration")?,
            center_fraction: o.float("center_fraction")?,
            sigma: o.float("sampling_sigma")?,
        };
        kt.plan()?;
        let scheme = o.text("encoding_scheme")?.to_owned();
        if scheme != "four_point_reference" {
            return Err(Error::Value(format!(
                "the 4D-flow phantom encodes three directions; {scheme:?} is not \
                 'four_point_reference'"
            )));
        }
        let (venc, noise_std) = (o.float("venc")?, o.float("noise_std")?);
        if venc.is_nan() || venc <= 0.0 || noise_std.is_nan() || noise_std < 0.0 {
            return Err(Error::Value(format!(
                "venc={venc} must be > 0 and noise_std={noise_std} >= 0"
            )));
        }
        Ok(Flow {
            spec,
            kt,
            venc,
            noise_std,
            scheme,
            split: o.text("split")?.to_owned(),
        })
    }

    fn derive(&self, _entries: &mut [Entry]) -> Result<()> {
        Ok(())
    }

    fn item(&self, _i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let x = e
            .slice
            .filter(|&x| x >= 0 && (x as usize) < self.spec.grid[0])
            .ok_or_else(|| {
                Error::Value(format!(
                    "flow_synthetic entry slice {:?} is not a readout index",
                    e.slice
                ))
            })?;
        let (subject, s, z) = (
            seed(e, "subject")?,
            seed(e, "subject_seed")?,
            seed(e, "noise_seed")?,
        );
        let d = self.draws(s as u64, z as u64)?;
        self.assemble(subject, x as usize, &d)
    }
}
