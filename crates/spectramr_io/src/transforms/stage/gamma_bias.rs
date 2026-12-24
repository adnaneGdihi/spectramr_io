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
use super::planned::{Twin, twin_call};
use super::{
    Drawn, ItemDesc, PerImage, Planned, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec,
    per_image, put, select_of,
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
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, true)
    }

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

impl RandomGamma {
    /// One item's draws and the `Gamma` they make; None when nothing is to run.
    fn twin(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Twin<Gamma>>> {
        let images = item.selected(&self.select, true);
        if images.is_empty() {
            return Ok(None);
        }
        let (lo, hi) = self.log_range;
        let mut values = Vec::with_capacity(images.len());
        for image in &images {
            let logs = ctx.uniform("RandomGamma", image.shape[0], lo, hi)?;
            values.push(logs.into_iter().map(f64::exp).collect::<Vec<_>>());
        }
        let names: Vec<String> = images.iter().map(|i| i.name.to_owned()).collect();
        let list = |v: &Vec<f64>| Meta::List(v.iter().map(|&g| Meta::Float(g)).collect());
        let drawn = vec![("gamma".into(), per_image(&names, &values, list))];
        let each = values.into_iter().map(Channels::Each);
        let stage = Gamma {
            gamma: PerImage::By(names.iter().cloned().zip(each).collect()),
            invert: false,
            select: self.select.clone(),
        };
        Ok(Some(Twin {
            name: "Gamma",
            stage,
            images: names,
            drawn,
            fixed: vec![("invert".into(), Meta::Bool(false))],
        }))
    }
}

impl Stage for RandomGamma {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(twin_call(self.twin(item, ctx)?, item))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        match self.twin(&ItemDesc::of(s), ctx)? {
            Some(twin) => twin.run(self.record, s, ctx),
            None => Ok(()),
        }
    }
}

pub struct BiasField {
    pub coefficients: PerImage<Vec<f64>>,
    pub order: PerImage<usize>,
    pub invert: bool,
    pub select: Select,
}

impl Stage for BiasField {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, true)
    }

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

impl RandomBiasField {
    /// One item's draws and the `BiasField` they make; None when nothing is to run.
    fn twin(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Twin<BiasField>>> {
        let names = item.names(&self.select, true);
        if names.is_empty() {
            return Ok(None);
        }
        let o = self.order;
        let n = (o + 1) * (o + 2) * (o + 3) / 6;
        let mut values = Vec::with_capacity(names.len());
        for _ in &names {
            values.push(ctx.uniform("RandomBiasField", n, self.range.0, self.range.1)?);
        }
        let list = |v: &Vec<f64>| Meta::List(v.iter().map(|&c| Meta::Float(c)).collect());
        let orders = vec![o; names.len()];
        let drawn = vec![
            ("coefficients".into(), per_image(&names, &values, list)),
            (
                "order".into(),
                per_image(&names, &orders, |&v| Meta::Int(v as i64)),
            ),
        ];
        let stage = BiasField {
            coefficients: PerImage::By(names.iter().cloned().zip(values).collect()),
            order: PerImage::All(o),
            invert: false,
            select: self.select.clone(),
        };
        Ok(Some(Twin {
            name: "BiasField",
            stage,
            images: names,
            drawn,
            fixed: vec![("invert".into(), Meta::Bool(false))],
        }))
    }
}

impl Stage for RandomBiasField {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(twin_call(self.twin(item, ctx)?, item))
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        match self.twin(&ItemDesc::of(s), ctx)? {
            Some(twin) => twin.run(self.record, s, ctx),
            None => Ok(()),
        }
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
