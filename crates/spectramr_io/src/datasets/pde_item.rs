//! What `BurgersDataset` and `DarcyDataset` share (`pde_synthetic.py`): the random-field options,
//! the item seed and its noise draw, the compute dtype, and the item: `input` and `target` images
//! (identity affine) held as `plan.as_float`, `mri` a second image over the target's tensor, then
//! the entry's stamps. The field and the solves are `kernels::synth`'s. Sample seeds follow
//! `pde_sample_seed`: `derive_seed(run_seed, "data_sample", ["pde_synthetic|<problem>|<split>|<i>"])`.

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::rng::{DrawId, Item as SeedItem};
use super::super::sample::array::PlaneElem;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::{Array, Domain, Entry as Slot, Image, Kind, Subject};
use super::held::held;
use super::index::Entry;
use super::item::{Item, Link};
use super::options::Options;
use super::steps::stamp;

/// Grid side, random-field prior, the run seed and the split that key each item's seed.
pub struct Grf {
    pub n: usize,
    pub length_scale: f64,
    pub smoothness: f64,
    pub run_seed: i64,
    pub split: String,
}

impl Grf {
    pub fn read(o: &Options<'_>) -> Result<Self> {
        let n = o.int("resolution")?;
        let (length_scale, smoothness) = (o.float("length_scale")?, o.float("smoothness")?);
        if n < 1 || !length_scale.is_finite() || !smoothness.is_finite() {
            return Err(Error::Value(format!(
                "synthetic PDE dataset: resolution={n} must be >= 1, length_scale={length_scale} \
                 and smoothness={smoothness} finite"
            )));
        }
        Ok(Grf {
            n: n as usize,
            length_scale,
            smoothness,
            run_seed: o.int("run_seed")?,
            split: o.text("split")?.to_owned(),
        })
    }

    /// Seed of item `i` of `problem`: the run seed's `data_sample` stream keyed on problem, split
    /// and index, so the run seed moves every item and no two splits share one.
    pub fn seed(&self, problem: &str, i: usize) -> Result<i64> {
        let id = DrawId::PdeSample {
            problem,
            split: &self.split,
            idx: i as u64,
        };
        let s = id.seed(SeedItem::Int(i128::from(self.run_seed)))?;
        i64::try_from(s).map_err(|_| Error::Value(format!("item {i}: seed {s} exceeds 63 bits")))
    }

    /// `_compute_dtype`: float64 when the plan holds float64, else float32.
    pub fn double(&self, plan: &PrecisionPlan) -> bool {
        plan.float_dtype(DType::F32) == DType::F64
    }
}

/// `n` standard normals of item seed `seed` (`np.random.default_rng(seed).standard_normal`), the
/// `pde_synthetic` stream rooted at the owner's seed, cast to `T`.
pub fn noise<T: FftReal>(seed: i64, family: &str, n: usize) -> Result<Vec<T>> {
    let s = DrawId::PdeNoise { family }.stream(SeedItem::Int(i128::from(seed)))?;
    let mut z = vec![0.0f64; n];
    s.fill_normal_f64(0, &mut z)?;
    Ok(z.into_iter().map(<T as Real>::from_f64).collect())
}

/// The `(input, target)` vectors as arrays of `shape`.
pub fn arrays<T: PlaneElem>(
    (a, b): (Vec<T>, Vec<T>),
    shape: &[usize],
) -> Result<(Array<'static>, Array<'static>)> {
    Ok((Array::owned(shape, a)?, Array::owned(shape, b)?))
}

/// Item `i` of a PDE family: the item seed through `pair64` or `pair32`, by the compute dtype.
#[allow(clippy::too_many_arguments)]
pub fn pde_sample(
    e: &Entry,
    problem: &str,
    grf: &Grf,
    plan: &PrecisionPlan,
    i: usize,
    shape: &[usize],
    pair32: impl FnOnce(i64) -> Result<(Vec<f32>, Vec<f32>)>,
    pair64: impl FnOnce(i64) -> Result<(Vec<f64>, Vec<f64>)>,
) -> Result<Item> {
    let seed = grf.seed(problem, i)?;
    let (a, b) = if grf.double(plan) {
        arrays(pair64(seed)?, shape)?
    } else {
        arrays(pair32(seed)?, shape)?
    };
    pde_item(e, plan, a, b)
}

/// The owner's `tio.Subject(input=, target=, mri=, file_id=)`, stamps from the entry.
pub fn pde_item(
    e: &Entry,
    plan: &PrecisionPlan,
    input: Array<'static>,
    target: Array<'static>,
) -> Result<Item> {
    pde_item_with(e, plan, input, target, Vec::new())
}

/// [`pde_item`] with `extra` entries after `mri`, before the stamps.
pub fn pde_item_with(
    e: &Entry,
    plan: &PrecisionPlan,
    input: Array<'static>,
    target: Array<'static>,
    extra: Vec<(String, Slot<'static>)>,
) -> Result<Item> {
    let image = |a: Array<'static>| -> Result<Slot<'static>> {
        let to = plan.as_float(a.dtype())?;
        let a = held(a, to)?;
        Ok(Slot::Image(Image::new(
            a,
            None,
            Kind::Scalar,
            Domain::Image,
        )?))
    };
    let mut slots = vec![
        ("input".to_owned(), image(input)?),
        ("target".to_owned(), image(target)?),
    ];
    let links = vec![Link::shared("mri", "target")];
    let mut order: Vec<String> = vec!["input".into(), "target".into(), "mri".into()];
    order.extend(extra.iter().map(|(k, _)| k.clone()));
    slots.extend(extra);
    stamp(&mut slots, &mut order, &e.meta);
    Ok(Item {
        subject: Subject::new(slots)?,
        links,
        order,
        plain: Vec::new(),
        notes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::super::rng::{Stream, derive_seed};
    use super::*;

    #[test]
    fn the_noise_stream_is_keyed_seed_family() {
        let mut z = vec![0.0f64; 5];
        let key = derive_seed(
            SeedItem::Int(-4),
            "pde_synthetic",
            &[SeedItem::Str("darcy")],
        )
        .unwrap();
        Stream::from_seed(key).fill_normal_f64(0, &mut z).unwrap();
        assert_eq!(noise::<f64>(-4, "darcy", 5).unwrap(), z);
    }
}
