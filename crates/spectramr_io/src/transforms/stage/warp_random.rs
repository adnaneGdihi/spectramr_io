//! `RandomAffine` and `RandomElasticDeformation`: the draws of `warp`'s stages. `RandomAffine` draws
//! `"RandomAffine.{scales,degrees,translation}"` (three uniforms each, inside its six-number
//! ranges); `RandomElasticDeformation` draws its float32 coarse field from one stream. Both record
//! their twins. Peak memory: the twin's.

use super::super::super::core::error::Result;
use super::super::super::rng::Stream;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::warp::{AffineParams, coarse_field};
use super::planned::{Twin, twin_call};
use super::warp::{Affine, Elastic, PadValue};
use super::{Drawn, ItemDesc, Planned, Published, Stage, StageCtx};

pub struct RandomAffine {
    pub scales: [f64; 6],
    pub degrees: [f64; 6],
    pub translation: [f64; 6],
    pub isotropic: bool,
    /// The twin's fixed arguments (centre, interpolation, pad rules, `check_shape`).
    pub twin: Affine,
    pub record: bool,
}

fn sextet(ctx: &mut StageCtx, op: &str, r: &[f64; 6]) -> Result<[f64; 3]> {
    let u = ctx.uniform(op, 3, 0.0, 1.0)?;
    Ok([0, 1, 2].map(|a| r[2 * a] + (r[2 * a + 1] - r[2 * a]) * u[a]))
}

impl RandomAffine {
    /// One item's draws and the `Affine` they make.
    fn twin(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Twin<Affine>> {
        let mut scales = sextet(ctx, "RandomAffine.scales", &self.scales)?;
        if self.isotropic {
            scales = [scales[0]; 3];
        }
        let degrees = sextet(ctx, "RandomAffine.degrees", &self.degrees)?;
        let translation = sextet(ctx, "RandomAffine.translation", &self.translation)?;
        let t = &self.twin;
        let tuple = |v: [f64; 3]| Meta::Tuple(v.map(Meta::Float).to_vec());
        let text = |v: &str| Meta::Str(v.into());
        let pad = match t.pad_value {
            PadValue::Number(v) => Meta::Float(v),
            PadValue::Minimum => text("minimum"),
            PadValue::Borders { otsu } => text(if otsu { "otsu" } else { "mean" }),
        };
        Ok(Twin {
            name: "Affine",
            images: item.names(&t.select, false),
            drawn: vec![
                ("scales".into(), tuple(scales)),
                ("degrees".into(), tuple(degrees)),
                ("translation".into(), tuple(translation)),
            ],
            fixed: vec![
                ("use_image_center".into(), Meta::Bool(t.params.image_centre)),
                ("invert_transform".into(), Meta::Bool(t.params.invert)),
                ("default_pad_value".into(), pad),
                ("default_pad_label".into(), Meta::Float(t.pad_label)),
                ("check_shape".into(), Meta::Bool(t.check_shape)),
                ("image_interpolation".into(), text(&t.image_interp)),
                ("label_interpolation".into(), text(&t.label_interp)),
            ],
            stage: Affine {
                params: AffineParams {
                    scales,
                    degrees,
                    translation,
                    ..t.params
                },
                image_interp: t.image_interp.clone(),
                label_interp: t.label_interp.clone(),
                select: t.select.clone(),
                ..*t
            },
        })
    }
}

impl Stage for RandomAffine {
    fn planned(&self) -> Planned {
        Planned::Draws
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        Ok(twin_call(Some(self.twin(item, ctx)?), item))
    }

    fn publish(&self, item: &ItemDesc<'_>) -> Result<Published> {
        self.twin.publish(item)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let twin = self.twin(&ItemDesc::of(s), ctx)?;
        twin.run(self.record, s, ctx)
    }
}

/// `RandomElasticDeformation.get_params`'s float32 coarse field `(nx, ny, nz, 3)` (flat): the
/// stream's uniforms through the owner's `(u - 0.5) * 2 * max`, the locked borders zeroed.
pub fn coarse_points(
    stream: &Stream,
    control: [usize; 3],
    max: [f64; 3],
    locked: usize,
) -> Result<Vec<f32>> {
    let mut u = vec![0f32; control.iter().product::<usize>() * 3];
    stream.fill_uniform_f32(0, &mut u)?;
    coarse_field(&mut u, control, max, locked)?;
    Ok(u)
}

pub struct RandomElastic {
    pub control: [usize; 3],
    pub locked: usize,
    /// The twin's fixed arguments; its points are drawn.
    pub twin: Elastic,
    pub record: bool,
}

impl RandomElastic {
    /// The twin with the points `stream` gives.
    fn drawn(&self, stream: &Stream) -> Result<Elastic> {
        let (c, t) = (self.control, &self.twin);
        let u = coarse_points(stream, c, t.max_displacement, self.locked)?;
        Ok(Elastic {
            shape: [c[0], c[1], c[2], 3],
            points: u.iter().map(|&v| v as f64).collect(),
            max_displacement: t.max_displacement,
            invert: false,
            image_interp: t.image_interp.clone(),
            label_interp: t.label_interp.clone(),
            select: t.select.clone(),
        })
    }
}

impl Stage for RandomElastic {
    fn planned(&self) -> Planned {
        self.twin.plan()
    }

    fn draw(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Drawn> {
        item.check_shape()?;
        let seed = ctx.stream("RandomElasticDeformation")?.seed();
        let mesh = self.control.map(|n| n.saturating_sub(3).max(1));
        self.twin.calls(item, mesh, Some(seed), ctx)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        s.spatial_shape()?;
        let stream = ctx.stream("RandomElasticDeformation")?;
        let twin = self.drawn(&stream)?;
        twin.apply(s, ctx)?;
        if self.record {
            let cp = Meta::Floats {
                shape: twin.shape.to_vec(),
                values: twin.points,
                f32: true,
            };
            s.add_stage("ElasticDeformation", vec![("control_points".into(), cp)]);
        }
        Ok(())
    }
}
