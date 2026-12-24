//! `RandomRicianNoise` of `data/transforms/intensity_augmentation.py` (`intensity_aug` holds the
//! other adapters): `sqrt((x + s n_r)^2 + (s n_i)^2)` per selected float image, the two normal
//! fields drawn from the stage stream or replayed per image (`fields`).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::refusal::Refusal;
use super::super::super::core::scoped_par;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::rician::rician_magnitude;
use super::super::super::sample::args::{Args, Opt, Spec, Ty};
use super::super::super::sample::array::{Array, PlaneElem};
use super::super::super::sample::subject::Subject;
use super::super::stage::{
    Drawn, ItemDesc, Planned, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec, put_computed,
    select_of,
};
use super::intensity_aug::per_image;

/// Per-image `(n_r, n_i)` normal fields, flat.
pub type Fields = Vec<(Vec<f64>, Vec<f64>)>;

pub struct RicianNoise {
    pub sigma: f64,
    pub select: Select,
}

impl StageSpec for RicianNoise {
    const SPEC: Spec = Spec {
        name: "RandomRicianNoise",
        options: &[
            Opt::required("noise_level", Ty::Number),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(RicianNoise {
            sigma: a.number("noise_level")?,
            select: select_of(a)?,
        })
    }
}

fn rician<T: Real + PlaneElem + Send + Sync>(
    v: &[T],
    sh: &[usize],
    re: &[f64],
    im: &[f64],
    s: f64,
    threads: usize,
) -> Result<Array<'static>> {
    let s = T::from_f64(s);
    let mut out = vec![T::from_f64(0.0); v.len()];
    let t = scoped_par::threads_for(std::mem::size_of_val(re), threads);
    scoped_par::try_for_each_run(&mut out, 4096, t, |at, run| -> Result<()> {
        let at = at * 4096;
        for (k, o) in run.iter_mut().enumerate() {
            let (x, a, b) = (v[at + k], re[at + k], im[at + k]);
            *o = rician_magnitude(x, T::from_f64(a), T::from_f64(b), s);
        }
        Ok(())
    })?;
    Array::owned(sh, out)
}

const OP: &str = "RandomRicianNoise";

impl Stage for RicianNoise {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        if self.sigma == 0.0 {
            return Ok(Drawn::Skip);
        }
        let mut seeds = Vec::new();
        for name in item.names(&self.select, true) {
            seeds.push((name, ctx.seed(OP)?));
        }
        Ok(if seeds.is_empty() {
            Drawn::Skip
        } else {
            Drawn::Seeds(seeds)
        })
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if self.sigma == 0.0 {
            return Ok(());
        }
        let names = self.select.names(s, true);
        let count = names.len();
        let given = ctx.replayed_as::<Fields>(OP, "fields", count as u64)?;
        let mut given = per_image(given, count, "fields")?.map(Vec::into_iter);
        for name in names {
            let x = s.image(&name)?.data();
            let n = x.len();
            let (re, im) = match given.as_mut().and_then(Iterator::next) {
                Some(g) => g,
                None => {
                    let st = ctx.stream(OP)?;
                    let (mut a, mut b) = (vec![0f64; n], vec![0f64; n]);
                    st.fill_normal_f64_threads(0, &mut a, ctx.threads)?;
                    st.fill_normal_f64_threads(n as u64, &mut b, ctx.threads)?;
                    (a, b)
                }
            };
            if re.len() != n || im.len() != n {
                return Err(Error::Value(format!(
                    "given fields of {} for {n} voxels",
                    re.len()
                )));
            }
            let sh = x.shape().to_vec();
            let out = match x.dtype() {
                DType::F32 => rician(x.view::<f32>()?, &sh, &re, &im, self.sigma, ctx.threads)?,
                DType::F64 => rician(x.view::<f64>()?, &sh, &re, &im, self.sigma, ctx.threads)?,
                d => {
                    return Err(Error::Type(format!(
                        "RandomRicianNoise on the plane adds noise to float32 or float64 \
                         magnitude images, not torch.{}",
                        d.name()
                    )));
                }
            };
            put_computed(s, &name, out)?;
        }
        Ok(())
    }
}
