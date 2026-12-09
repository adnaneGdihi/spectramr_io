//! `Ghosting`, `Spike` and their random versions (`data/volumes/{ghosting,spike}.py`) on the
//! scalar images a transform selects, over `transforms::kspace` (float32, float64 kept). A
//! parameter that leaves an image unchanged (no ghost, zero intensity, no spike) leaves its data
//! untouched. The random versions draw per image, in the owner's order, from
//! `"RandomGhosting.{num_ghosts,axis,intensity,restore}"` and `"RandomSpike.{num_spikes,
//! intensity,positions}"`, and record their twins. Peak memory: one output per image at a time.

use super::super::super::core::error::Result;
use super::super::super::core::refusal::Refusal;
use super::super::super::sample::args::{Args, Opt, Spec, Ty, count_of, number_of, rows_of};
use super::super::super::sample::subject::{Meta, Subject};
use super::super::kspace::{ghosting, spike};
use super::intensity::on_work;
use super::{
    PerImage, SELECT_OPTIONS, Select, Stage, StageCtx, StageSpec, per_image, put, select_of,
};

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

impl Stage for RandomGhosting {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.select.names(s, true);
        if names.is_empty() {
            return Ok(());
        }
        let (mut ng, mut ax, mut it, mut rs) = (vec![], vec![], vec![], vec![]);
        for name in &names {
            let two_d = s.image(name)?.is_2d();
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
        let by = |v: &[u64]| PerImage::By(names.iter().cloned().zip(v.iter().copied()).collect());
        let twin = Ghosting {
            num_ghosts: by(&ng),
            axis: by(&ax),
            intensity: PerImage::By(names.iter().cloned().zip(it.iter().copied()).collect()),
            restore: PerImage::By(names.iter().cloned().zip(rs.iter().copied()).collect()),
            select: self.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let int = |v: &u64| Meta::Int(*v as i64);
            let opt = |v: &Option<f64>| v.map_or(Meta::None, Meta::Float);
            let params = vec![
                ("num_ghosts".into(), per_image(&names, &ng, int)),
                ("axis".into(), per_image(&names, &ax, int)),
                (
                    "intensity".into(),
                    per_image(&names, &it, |v| Meta::Float(*v)),
                ),
                ("restore".into(), per_image(&names, &rs, opt)),
            ];
            s.add_stage("Ghosting", params);
        }
        Ok(())
    }
}

pub struct Spike {
    pub positions: PerImage<Vec<[f64; 3]>>,
    pub intensity: PerImage<f64>,
    pub invert: bool,
    pub select: Select,
}

impl Stage for Spike {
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

impl Stage for RandomSpike {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let names = self.select.names(s, true);
        if names.is_empty() {
            return Ok(());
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
        let twin = Spike {
            positions: PerImage::By(names.iter().cloned().zip(pos.iter().cloned()).collect()),
            intensity: PerImage::By(names.iter().cloned().zip(its.iter().copied()).collect()),
            invert: false,
            select: self.select.clone(),
        };
        twin.apply(s, ctx)?;
        if self.record {
            let array = |p: &Vec<[f64; 3]>| Meta::Floats {
                shape: vec![p.len(), 3],
                values: p.iter().flatten().copied().collect(),
                f32: false,
            };
            let params = vec![
                ("spikes_positions".into(), per_image(&names, &pos, array)),
                (
                    "intensity".into(),
                    per_image(&names, &its, |v| Meta::Float(*v)),
                ),
            ];
            s.add_stage("Spike", params);
        }
        Ok(())
    }
}

fn restore_of(v: &Meta) -> Option<Option<f64>> {
    match v {
        Meta::None => Some(None),
        x => number_of(x).map(Some),
    }
}

impl StageSpec for RandomGhosting {
    const SPEC: Spec = Spec {
        name: "RandomGhosting",
        options: &[
            Opt::required("num_ghosts_range", Ty::Any),
            Opt::required("axes", Ty::Any),
            Opt::required("intensity_range", Ty::Any),
            Opt::required("restore", Ty::Any),
            Opt::required("record", Ty::Bool),
            Opt::any("orientation_checked"),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        let axes = a.value("axes")?;
        let (Meta::List(l) | Meta::Tuple(l)) = axes else {
            return Err(a.wrong_value("axes"));
        };
        let mut ints = Vec::new();
        for x in l {
            match x {
                Meta::Int(i) => ints.push(*i as u64),
                Meta::Str(_)
                    if a.optional("orientation_checked")?
                        .is_some_and(|c| *c != Meta::None) => {}
                Meta::Str(_) => {
                    return Err(Refusal::NeedsPython {
                        kind: Self::SPEC.name.into(),
                    });
                }
                _ => return Err(a.wrong_value("axes")),
            }
        }
        let restore = match a.value("restore")? {
            Meta::None => None,
            _ => Some(a.range("restore")?),
        };
        Ok(RandomGhosting {
            num_ghosts: a.count_range("num_ghosts_range")?,
            axes: ints,
            intensity: a.range("intensity_range")?,
            restore,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}

impl StageSpec for Ghosting {
    const SPEC: Spec = Spec {
        name: "Ghosting",
        options: &[
            Opt::required("num_ghosts", Ty::Any),
            Opt::required("axis", Ty::Any),
            Opt::required("intensity", Ty::Any),
            Opt::required("restore", Ty::Any),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(Ghosting {
            num_ghosts: a.per_image("num_ghosts", Ty::Int, count_of)?,
            axis: a.per_image("axis", Ty::Int, count_of)?,
            intensity: a.per_image("intensity", Ty::Number, number_of)?,
            restore: a.per_image("restore", Ty::Any, restore_of)?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for Spike {
    const SPEC: Spec = Spec {
        name: "Spike",
        options: &[
            Opt::required("spikes_positions", Ty::Any),
            Opt::required("intensity", Ty::Any),
            Opt::required("invert", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(Spike {
            positions: a.per_image("spikes_positions", Ty::Any, rows_of)?,
            intensity: a.per_image("intensity", Ty::Number, number_of)?,
            invert: a.flag("invert")?,
            select: select_of(a)?,
        })
    }
}

impl StageSpec for RandomSpike {
    const SPEC: Spec = Spec {
        name: "RandomSpike",
        options: &[
            Opt::required("num_spikes_range", Ty::Any),
            Opt::required("intensity_range", Ty::Any),
            Opt::required("record", Ty::Bool),
            SELECT_OPTIONS[0],
            SELECT_OPTIONS[1],
        ],
    };

    fn build(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        Ok(RandomSpike {
            num_spikes: a.count_range("num_spikes_range")?,
            intensity: a.range("intensity_range")?,
            select: select_of(a)?,
            record: a.flag("record")?,
        })
    }
}
