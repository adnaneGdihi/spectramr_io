//! `Ghosting`, `Spike` and their random versions (`data/volumes/{ghosting,spike}.py`) on the
//! scalar images a transform selects, over `transforms::kspace` (float32, float64 kept). A
//! parameter that leaves an image unchanged (no ghost, zero intensity, no spike) leaves its data
//! untouched. The random versions draw per image, in the owner's order, from
//! `"RandomGhosting.{num_ghosts,axis,intensity,restore}"` and `"RandomSpike.{num_spikes,
//! intensity,positions}"`, and record their twins. Their builds are `artifacts_spec.rs`.
//! Peak memory: one output per image at a time.

use super::super::super::core::error::Result;
use super::super::super::sample::subject::{Meta, Subject};
use super::super::kspace::{ghosting, spike};
use super::intensity::on_work;
use super::planned::{Twin, twin_call};
use super::{Drawn, ItemDesc, PerImage, Planned, Select, Stage, StageCtx, per_image, put};

fn volume(s: &[usize]) -> [usize; 4] {
    [s[0], s[1], s[2], s[3]]
}

pub struct Ghosting {
    pub num_ghosts: PerImage<u64>,
    pub axis: PerImage<u64>,
    pub intensity: PerImage<f64>,
    pub restore: PerImage<Option<f64>>,
    pub select: Select,
}

impl Stage for Ghosting {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, true)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let axis = self.axis.get(&name)? as usize;
            let n = self.num_ghosts.get(&name)? as usize;
            let i = self.intensity.get(&name)?;
            let r = self.restore.get(&name)?;
            if n == 0 || i == 0.0 {
                continue;
            }
            let x = s.image(&name)?.data();
            let (shape, t) = (volume(x.shape()), ctx.threads);
            let (out, ()) = on_work(
                x,
                true,
                |a, b| ghosting(a, shape, axis, n, i, r, b, t),
                |a, b| ghosting(a, shape, axis, n, i, r, b, t),
            )?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct RandomGhosting {
    pub num_ghosts: (u64, u64),
    /// The integer axes (an axis named by orientation is the owner's no-op).
    pub axes: Vec<u64>,
    pub intensity: (f64, f64),
    pub restore: Option<(f64, f64)>,
    pub select: Select,
    pub record: bool,
}

impl RandomGhosting {
    /// One item's draws and the `Ghosting` they make; None when nothing is to run.
    fn twin(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Twin<Ghosting>>> {
        let images = item.selected(&self.select, true);
        if images.is_empty() {
            return Ok(None);
        }
        let (mut ng, mut ax, mut it, mut rs) = (vec![], vec![], vec![], vec![]);
        for image in &images {
            let two_d = image.is_2d();
            let axes: Vec<u64> = self
                .axes
                .iter()
                .copied()
                .filter(|&a| !two_d || a != 2)
                .collect();
            let (lo, hi) = self.num_ghosts;
            ng.push(lo + ctx.below("RandomGhosting.num_ghosts", hi - lo + 1, 1)?[0]);
            ax.push(axes[ctx.below("RandomGhosting.axis", axes.len() as u64, 1)?[0] as usize]);
            let (a, b) = self.intensity;
            it.push(ctx.uniform("RandomGhosting.intensity", 1, a, b)?[0]);
            rs.push(match self.restore {
                Some((a, b)) => Some(ctx.uniform("RandomGhosting.restore", 1, a, b)?[0]),
                None => None,
            });
        }
        let names: Vec<String> = images.iter().map(|i| i.name.to_owned()).collect();
        let by = |v: &[u64]| PerImage::By(names.iter().cloned().zip(v.iter().copied()).collect());
        let int = |v: &u64| Meta::Int(*v as i64);
        let opt = |v: &Option<f64>| v.map_or(Meta::None, Meta::Float);
        let drawn = vec![
            ("num_ghosts".into(), per_image(&names, &ng, int)),
            ("axis".into(), per_image(&names, &ax, int)),
            (
                "intensity".into(),
                per_image(&names, &it, |v| Meta::Float(*v)),
            ),
            ("restore".into(), per_image(&names, &rs, opt)),
        ];
        let stage = Ghosting {
            num_ghosts: by(&ng),
            axis: by(&ax),
            intensity: PerImage::By(names.iter().cloned().zip(it).collect()),
            restore: PerImage::By(names.iter().cloned().zip(rs).collect()),
            select: self.select.clone(),
        };
        Ok(Some(Twin {
            name: "Ghosting",
            stage,
            images: names,
            drawn,
            fixed: Vec::new(),
        }))
    }
}

impl Stage for RandomGhosting {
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

pub struct Spike {
    pub positions: PerImage<Vec<[f64; 3]>>,
    pub intensity: PerImage<f64>,
    pub invert: bool,
    pub select: Select,
}

impl Stage for Spike {
    fn planned(&self) -> Planned {
        Planned::PerImage
    }

    fn images(&self, item: &ItemDesc<'_>) -> Vec<String> {
        item.names(&self.select, true)
    }

    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        for name in self.select.names(s, true) {
            let p = self.positions.get(&name)?;
            let i = self.intensity.get(&name)?;
            if i == 0.0 || p.is_empty() {
                continue;
            }
            let x = s.image(&name)?.data();
            let (shape, t, inv) = (volume(x.shape()), ctx.threads, self.invert);
            let (out, ()) = on_work(
                x,
                true,
                |a, b| spike(a, shape, &p, i, inv, b, t),
                |a, b| spike(a, shape, &p, i, inv, b, t),
            )?;
            put(s, &name, out)?;
        }
        Ok(())
    }
}

pub struct RandomSpike {
    pub num_spikes: (u64, u64),
    pub intensity: (f64, f64),
    pub select: Select,
    pub record: bool,
}

impl RandomSpike {
    /// One item's draws and the `Spike` they make; None when nothing is to run.
    fn twin(&self, item: &ItemDesc<'_>, ctx: &mut StageCtx) -> Result<Option<Twin<Spike>>> {
        let names = item.names(&self.select, true);
        if names.is_empty() {
            return Ok(None);
        }
        let (mut pos, mut its) = (Vec::new(), Vec::new());
        for _ in &names {
            let (lo, hi) = self.num_spikes;
            let n = lo + ctx.below("RandomSpike.num_spikes", hi - lo + 1, 1)?[0];
            let (a, b) = self.intensity;
            its.push(ctx.uniform("RandomSpike.intensity", 1, a, b)?[0]);
            let u = if n > 0 {
                ctx.uniform("RandomSpike.positions", 3 * n as usize, 0.0, 1.0)?
            } else {
                Vec::new()
            };
            pos.push(u.chunks(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>());
        }
        let array = |p: &Vec<[f64; 3]>| Meta::Floats {
            shape: vec![p.len(), 3],
            values: p.iter().flatten().copied().collect(),
            f32: false,
        };
        let drawn = vec![
            ("spikes_positions".into(), per_image(&names, &pos, array)),
            (
                "intensity".into(),
                per_image(&names, &its, |v| Meta::Float(*v)),
            ),
        ];
        let stage = Spike {
            positions: PerImage::By(names.iter().cloned().zip(pos).collect()),
            intensity: PerImage::By(names.iter().cloned().zip(its).collect()),
            invert: false,
            select: self.select.clone(),
        };
        Ok(Some(Twin {
            name: "Spike",
            stage,
            images: names,
            drawn,
            fixed: vec![("invert".into(), Meta::Bool(false))],
        }))
    }
}

impl Stage for RandomSpike {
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
