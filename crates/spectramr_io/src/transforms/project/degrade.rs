//! `Degrade`: one degradation of `degrade/` at severity theta on each selected intensity image,
//! each slice on its own or the image as one volume. Without a given seed the stage draws, per
//! image, `"Degrade.theta"` (a range only) and `"Degrade.seed"` (the kernel's master seed, below
//! 2^31) from the sample's counter-keyed streams, and records them: an entry with its `theta` and
//! `seed` maps runs the same call again. Equivalence: the direct native call, bitwise.
//!
//! Inputs an axis reads are arrays the caller gave, or subject images on the degraded image's
//! grid, which are then not degraded themselves. `voxel_mm` comes from the image's affine unless
//! given. Peak memory per image: the canonical input and output, and each input in float64.

use super::super::super::core::error::{Error, Result};
use super::super::super::degrade::inputs::Input;
use super::super::super::degrade::served::{Acq, COMPLEX, Served};
use super::super::super::degrade::volume::geometry::{Fields, Geometry};
use super::super::super::degrade::volume::{VolumeCall, apply_volume};
use super::super::super::degrade::{self, Call, Draws, Inputs, Pool, Source};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::stage::{
    Drawn, ItemDesc, PerImage, Planned, Select, Stage, StageCtx, per_image, put,
};
use super::degrade_layout::{Layout, dims_of, map_of, on_canon};

pub const TAG: &str = "Degrade";

#[derive(Clone, Debug)]
pub enum Theta {
    Given(PerImage<f64>),
    Range(f64, f64),
}

pub struct Degrade {
    pub source: Source,
    pub axis: String,
    pub acq: Acq,
    pub theta: Theta,
    /// The kernels' master seed; `None` draws one per image.
    pub seed: Option<PerImage<i64>>,
    pub pe_w: bool,
    pub geometry: Fields,
    pub options: Vec<(String, Meta)>,
    /// Inputs given as arrays, or stated absent.
    pub given: Vec<Input>,
    /// `(input, image)` of each input read from a subject image.
    pub images: Vec<(String, String)>,
    /// The voxels of `images` on the host, in order, for a device call.
    pub image_arrays: Option<Vec<Array<'static>>>,
    pub served: Served,
    pub record: bool,
    pub select: Select,
}

/// One kernel call of the stage.
pub struct Job {
    pub theta: f64,
    pub seed: i128,
    /// `None`: each slice on its own.
    pub geometry: Option<Geometry>,
    pub inputs: Inputs,
}

impl Degrade {
    pub fn layout(&self) -> Layout {
        Layout {
            pe_w: self.pe_w,
            volume: self.acq != Acq::Slice,
        }
    }

    /// The selected images but those the axis reads.
    fn targets(&self, item: &ItemDesc<'_>) -> Vec<String> {
        let mut names = item.names(&self.select, true);
        names.retain(|n| self.images.iter().all(|(_, image)| image != n));
        names
    }

    /// `(theta, seed)` of each image, drawn when no seed was given.
    fn draws(&self, names: &[String], ctx: &mut StageCtx) -> Result<Vec<(f64, i64)>> {
        let one = |name: &String| {
            let theta = match &self.theta {
                Theta::Given(v) => v.get(name)?,
                Theta::Range(lo, hi) => ctx.uniform("Degrade.theta", 1, *lo, *hi)?[0],
            };
            let seed = match &self.seed {
                Some(v) => v.get(name)?,
                None => ctx.below("Degrade.seed", 1 << 31, 1)?[0] as i64,
            };
            Ok((theta, seed))
        };
        names.iter().map(one).collect()
    }

    /// The call on image `name` of `spacing` `(W, H, D)` mm, with the map inputs `maps`.
    pub fn job(
        &self,
        name: &str,
        (theta, seed): (f64, i64),
        spacing: [f64; 3],
        maps: Vec<Input>,
    ) -> Result<Job> {
        let voxel = self.layout().voxel(spacing);
        let reads = self.served.inputs.contains(&"voxel_mm");
        let mut inputs = [self.given.clone(), maps].concat();
        let from_affine = reads && inputs.iter().all(|i| i.name != "voxel_mm");
        let geometry = match self.acq {
            Acq::Slice => None,
            Acq::Volume(_) => Some(self.geometry.clone()),
        };
        let unsized_volume = geometry.as_ref().is_some_and(|g| g.voxel_mm.is_none());
        if (from_affine || unsized_volume) && !voxel.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(Error::Value(format!(
                "{TAG}: the affine of image {name:?} gives spacing {spacing:?} mm (W, H, D), \
                 which is not three positive sizes, so voxel_mm is not derivable for {}",
                self.axis
            )));
        }
        if from_affine {
            inputs.push(Input {
                name: "voxel_mm".into(),
                shape: vec![3],
                values: degrade::inputs::Values::Real(voxel.to_vec()),
            });
        }
        let sized = |mut g: Fields| {
            g.voxel_mm.get_or_insert_with(|| voxel.to_vec());
            Geometry::from_fields(&g)
        };
        Ok(Job {
            theta,
            seed: seed.into(),
            geometry: geometry.map(sized).transpose()?,
            inputs: Inputs::new(inputs)?,
        })
    }

    /// Refuses a magnitude image for an axis that moves only its phase.
    pub fn check_image(&self, name: &str, complex: bool) -> Result<()> {
        if complex || !self.served.requires.contains(&COMPLEX) {
            return Ok(());
        }
        Err(Error::Value(format!(
            "{TAG}: {} moves only phase, and image {name:?} is a real magnitude image, which \
             would come back unchanged; give a complex image",
            self.axis
        )))
    }

    /// The map input `input` from the voxels `a` of image `image`, for a target of `dims`.
    pub fn map(
        &self,
        (input, image): &(String, String),
        a: &Array<'_>,
        dims: [usize; 4],
        threads: usize,
    ) -> Result<Input> {
        if dims_of(a, TAG, image)?[1..] != dims[1..] {
            return Err(Error::Value(format!(
                "{TAG}: image {image:?} (input {input}) has shape {:?}, not the (W, H, D) = {:?} \
                 of the image it describes",
                a.shape(),
                &dims[1..]
            )));
        }
        map_of(input, a, self.layout(), threads)
    }

    fn host(
        &self,
        s: &Subject<'_>,
        name: &str,
        draw: (f64, i64),
        threads: usize,
    ) -> Result<Array<'static>> {
        let image = s.image(name)?;
        let x = image.data();
        self.check_image(name, x.dtype().is_complex())?;
        let dims = dims_of(x, TAG, &format!("image {name:?}"))?;
        let read = |m: &(String, String)| {
            let map = s.image(&m.1).map_err(|_| absent(m))?;
            self.map(m, map.data(), dims, threads)
        };
        let maps = self.images.iter().map(read).collect::<Result<_>>()?;
        let job = self.job(name, draw, image.spacing(), maps)?;
        let pool = degrade_pool(self)?;
        let none = Draws::default();
        let layout = self.layout();
        on_canon(
            x,
            layout,
            (TAG, &format!("image {name:?}")),
            threads,
            |x, o| {
                let shape = layout.shape(dims);
                match &job.geometry {
                    None => {
                        let call = self.slice_call(&job, shape, pool, threads);
                        degrade::apply(&call, x, o, &self.options, &none, &job.inputs)
                    }
                    Some(g) => {
                        let call = self.volume_call(&job, g, shape, threads);
                        apply_volume(&call, x, o, &self.options, &none, &job.inputs)
                    }
                }
            },
        )
    }

    pub fn slice_call<'a>(
        &'a self,
        job: &Job,
        shape: [usize; 4],
        pool: Option<Pool>,
        threads: usize,
    ) -> Call<'a> {
        Call {
            source: self.source,
            name: &self.axis,
            shape,
            theta: job.theta,
            master_seed: Some(job.seed),
            threads,
            pool,
            chain: &[],
        }
    }

    /// The call on one volume whose [`Layout::shape`] is `(C, D, PE, RO)`.
    pub fn volume_call<'a>(
        &'a self,
        job: &Job,
        geometry: &'a Geometry,
        [c, d, pe, ro]: [usize; 4],
        threads: usize,
    ) -> VolumeCall<'a> {
        VolumeCall {
            name: &self.axis,
            shape: [1, c, d, pe, ro],
            theta: job.theta,
            master_seed: Some(job.seed),
            threads,
            geometry,
        }
    }
}

/// An image's statistic is over the image, as the 2-D stage pools it; volumes pool none.
pub fn degrade_pool(st: &Degrade) -> Result<Option<Pool>> {
    Ok(match st.acq {
        Acq::Slice => degrade::pooled(st.source, &st.axis)?.then_some(Pool::Call),
        Acq::Volume(_) => None,
    })
}

/// The refusal of an input whose image the subject does not hold.
pub fn absent((input, image): &(String, String)) -> Error {
    Error::Key(format!(
        "{TAG}: input {input} is read from image {image:?}, which the subject does not hold"
    ))
}

impl Stage for Degrade {
    fn planned(&self) -> Planned {
        match self.seed {
            Some(_) => Planned::PerImage,
            None => Planned::Draws,
        }
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        self.targets(item)
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        let names = self.targets(item);
        if names.is_empty() {
            return Ok(Drawn::Skip);
        }
        let drawn = self.draws(&names, ctx)?;
        let own = |(name, (theta, seed))| {
            let options = vec![
                ("theta".into(), Meta::Float(theta)),
                ("seed".into(), Meta::Int(seed)),
            ];
            (name, options, None)
        };
        Ok(Drawn::Images(
            names.into_iter().zip(drawn).map(own).collect(),
        ))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.targets(&ItemDesc::of(s));
        let drawn = self.draws(&names, ctx)?;
        for (name, draw) in names.iter().zip(&drawn) {
            let out = self.host(s, name, *draw, ctx.threads)?;
            put(s, name, out)?;
        }
        if self.record && !names.is_empty() {
            let applied = vec![
                (
                    "theta".into(),
                    per_image(&names, &drawn, |d| Meta::Float(d.0)),
                ),
                ("seed".into(), per_image(&names, &drawn, |d| Meta::Int(d.1))),
            ];
            s.add_stage(TAG, applied);
        }
        Ok(())
    }
}
