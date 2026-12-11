//! `Gamma`, `RandomGamma`, `BiasField` and `RandomBiasField` (`data/volumes/intensity.py`) on the
//! scalar images a transform selects. Gamma computes in float32 (`tensor.float()`); the bias field
//! keeps float64 and multiplies by `exp(polynomial)` (divides when inverted). The random ones draw
//! per image (`"RandomGamma"`: one log-gamma per channel, mapped through libm `exp`;
//! `"RandomBiasField"`: the polynomial's coefficients), one stream each, and record their twin.
//! Peak memory: one output and one float32 promotion per image at a time.

use super::super::super::core::error::Result;
use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty, number_of, numbers_of};
use super::super::super::sample::subject::{Meta, Subject};
use super::super::intensity::{bias_field_threads, gamma, multiply_field};
use super::intensity::on_work;
use super::{
    PerImage, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec, per_image, put, select_of,
};

/// A per-channel parameter: one value for every channel (`to_tuple` repeats it) or a sequence.
#[derive(Clone, Debug)]
pub enum Channels {
    One(f64),
    Each(Vec<f64>),
}

impl Channels {
    pub fn values(&self, channels: usize) -> Vec<f64> {
        match self {
            Channels::One(v) => vec![*v; channels],
            Channels::Each(v) => v.clone(),
        }
    }
}

pub struct Gamma {
    pub gamma: PerImage<Channels>,
    pub invert: bool,
    pub select: Select,
}

impl Stage for Gamma {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let x = s.image(&name)?.data();
            let channels = x.shape().first().copied().unwrap_or(0);
            let g = self.gamma.get(&name)?.values(channels);
            let (t, inv) = (ctx.threads, self.invert);
            let (out, ()) = on_work(
                x,
                false,
                |src, dst| gamma(src, channels, &g, inv, dst, t),
                |src, dst| gamma(src, channels, &g, inv, dst, t),
            )?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct RandomGamma {
    pub log_range: (f64, f64),
    pub select: Select,
    pub record: bool,
}

impl Stage for RandomGamma {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.select.names(s, true);
        if names.is_empty() {
            return Ok(());
        }
        let (lo, hi) = self.log_range;
        let mut drawn = Vec::with_capacity(names.len());
        for name in &names {
            let channels = s.image(name)?.data().shape().first().copied().unwrap_or(0);
            let logs = ctx.uniform("RandomGamma", channels, lo, hi)?;
            drawn.push(logs.into_iter().map(f64::exp).collect::<Vec<_>>());
        }
        let twin = Gamma {
            gamma: PerImage::By(
                names
                    .iter()
                    .cloned()
                    .zip(drawn.iter().cloned().map(Channels::Each))
                    .collect(),
            ),
            invert: false,
            select: self.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let list = |v: &Vec<f64>| Meta::List(v.iter().map(|&g| Meta::Float(g)).collect());
            s.add_stage(
                "Gamma",
                vec![("gamma".into(), per_image(&names, &drawn, list))],
            );
        }
        Ok(())
    }
}

pub struct BiasField {
    pub coefficients: PerImage<Vec<f64>>,
    pub order: PerImage<usize>,
    pub invert: bool,
    pub select: Select,
}

impl Stage for BiasField {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let image = s.image(&name)?;
            let (c, o) = (self.coefficients.get(&name)?, self.order.get(&name)?);
            let field = bias_field_threads(image.spatial_shape(), o, &c, self.invert, ctx.threads)?;
            let t = ctx.threads;
            let (out, ()) = on_work(
                image.data(),
                true,
                |src, dst| multiply_field(src, &field, dst, t),
                |src, dst| multiply_field(src, &field, dst, t),
            )?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct RandomBiasField {
    pub range: (f64, f64),
    pub order: usize,
    pub select: Select,
    pub record: bool,
}

impl Stage for RandomBiasField {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.select.names(s, true);
        if names.is_empty() {
            return Ok(());
        }
        let o = self.order;
        let n = (o + 1) * (o + 2) * (o + 3) / 6;
        let mut drawn = Vec::with_capacity(names.len());
        for _ in &names {
            drawn.push(ctx.uniform("RandomBiasField", n, self.range.0, self.range.1)?);
        }
        let by = |v: Vec<Vec<f64>>| PerImage::By(names.iter().cloned().zip(v).collect());
        let twin = BiasField {
            coefficients: by(drawn.clone()),
            order: PerImage::All(o),
            invert: false,
            select: self.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let list = |v: &Vec<f64>| Meta::List(v.iter().map(|&c| Meta::Float(c)).collect());
            let orders = vec![o; names.len()];
            s.add_stage(
                "BiasField",
                vec![
                    ("coefficients".into(), per_image(&names, &drawn, list)),
                    (
                        "order".into(),
                        per_image(&names, &orders, |&v| Meta::Int(v as i64)),
                    ),
                ],
            );
        }
        Ok(())
    }
}

fn channels_of(v: &Meta) -> Option<Channels> {
    number_of(v)
        .map(Channels::One)
        .or_else(|| numbers_of(v).map(Channels::Each))
}

fn order_of(v: &Meta) -> Option<usize> {
    match v {
        Meta::Int(i) => usize::try_from(*i).ok(),
        _ => None,
    }
}

impl StageSpec for Gamma {
    const SPEC: Spec = Spec {
        name: "Gamma",
        options: &[
            Opt::required("gamma", Ty::Any),
            Opt::required("invert", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(Gamma {
            gamma: a.per_image("gamma", Ty::Any, channels_of)?,
            invert: a.flag("invert")?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for RandomGamma {
    const SPEC: Spec = Spec {
        name: "RandomGamma",
        options: &[
            Opt::required("log_gamma_range", Ty::Any),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(RandomGamma {
            log_range: a.range("log_gamma_range")?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

impl StageSpec for BiasField {
    const SPEC: Spec = Spec {
        name: "BiasField",
        options: &[
            Opt::required("coefficients", Ty::Any),
            Opt::required("order", Ty::Any),
            Opt::required("invert", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(BiasField {
            coefficients: a.per_image("coefficients", Ty::Any, numbers_of)?,
            order: a.per_image("order", Ty::Int, order_of)?,
            invert: a.flag("invert")?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for RandomBiasField {
    const SPEC: Spec = Spec {
        name: "RandomBiasField",
        options: &[
            Opt::required("coefficients_range", Ty::Any),
            Opt::required("order", Ty::Int),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let order = a.int("order")?;
        Ok(RandomBiasField {
            range: a.range("coefficients_range")?,
            order: usize::try_from(order).map_err(|_| a.wrong_value("order"))?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}
