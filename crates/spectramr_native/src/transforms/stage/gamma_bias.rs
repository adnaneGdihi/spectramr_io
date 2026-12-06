//! `Gamma`, `RandomGamma`, `BiasField` and `RandomBiasField` (`data/volumes/intensity.py`) on the
//! scalar images a transform selects. Gamma computes in float32 (`tensor.float()`); the bias field
//! keeps float64 and multiplies by `exp(polynomial)` (divides when inverted). The random ones draw
//! per image (`"RandomGamma"`: one log-gamma per channel, mapped through libm `exp`;
//! `"RandomBiasField"`: the polynomial's coefficients), one stream each, and record their twin.
//! Peak memory: one output and one float32 promotion per image at a time.

use super::super::super::core::error::Result;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::intensity::{bias_field, gamma, multiply_field};
use super::intensity::on_work;
use super::{PerImage, Select, Stage, StageCtx, per_image, put};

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
            let field = bias_field(image.spatial_shape(), o, &c, self.invert)?;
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
