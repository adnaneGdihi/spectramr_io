//! `Cursor`: walks a `Compose`/`OneOf` tree for a batch and says which stage the device runs
//! next, on which items and with which draws. Each item keeps its own `StageCtx`, so gates,
//! `OneOf` choices and stage draws advance its counter exactly as `Node::run` does on the host.
//! The items a gate or a choice leaves out are known here, so no mask reaches the device.
//! Peak memory: the pending nodes and the drawn parameters.

use super::super::super::core::error::{Error, Result};
use super::chain::passes;
use super::sharing;
use super::{Drawn, Gate, ItemDesc, Node, Options, Planned, Published, Stage, StageCtx};

/// One image's device call: per item of the call, its options and its stream key.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImageCall {
    pub image: String,
    pub options: Vec<Options>,
    pub seeds: Option<Vec<u64>>,
}

/// The device work of one stage.
#[derive(Clone, Debug, PartialEq)]
pub enum Work {
    /// A Python step, `id` its number: the caller draws its gate and runs it, or asks it whether it
    /// leaves the items unchanged.
    Python,
    /// No device call.
    Nothing,
    /// One call on the batch, with the items' stream keys when the stage drew one.
    Batch(Option<Vec<u64>>),
    /// One call per image. `twin` names the deterministic stage whose whole options are given;
    /// without it the options extend the stage's own.
    Images {
        twin: Option<&'static str>,
        calls: Vec<ImageCall>,
    },
}

/// An image, and the others over its buffer that its output also serves.
pub type Served = (String, Vec<String>);

/// The next stage of the chain.
#[derive(Clone, Debug, PartialEq)]
pub struct Next {
    /// The stage's node id.
    pub id: u32,
    /// The batch items it runs on, ascending.
    pub rows: Vec<usize>,
    pub work: Work,
    /// Per item of `rows`, the metadata to publish after the work.
    pub published: Vec<Published>,
    /// The images one call serves together (`sharing`); the served ones have no call.
    pub once: Vec<Served>,
}

const UNEVEN: &str = "the items of one device chain must hold the same images in the same order";

pub struct Cursor {
    /// `(path of a node from the root, the items that reach it)`, the next one last.
    pending: Vec<(Vec<usize>, Vec<usize>)>,
    items: Vec<StageCtx>,
}

fn at<'n>(root: &'n Node, path: &[usize]) -> &'n Node {
    path.iter().fold(root, |n, &i| match n {
        Node::Compose { children, .. } | Node::OneOf { children, .. } => &children[i],
        _ => unreachable!("a path only descends through containers"),
    })
}

/// Refuses, by name, the first stage of the tree a device chain cannot run. Python steps are
/// the binding's to refuse: only it can ask one what it does.
pub fn check(node: &Node) -> Result<()> {
    match node {
        Node::Compose { children, .. } | Node::OneOf { children, .. } => {
            children.iter().try_for_each(check)
        }
        Node::Python { .. } => Ok(()),
        Node::Stage { gate, stage, .. } => match stage.planned() {
            Planned::Refused(why) => Err(Error::Unsupported(format!(
                "{} has no place in a device chain: {why}",
                gate.name
            ))),
            _ => Ok(()),
        },
    }
}

impl Cursor {
    /// A cursor over `root` for one context per batch item; refuses what [`check`] refuses.
    pub fn new(root: &Node, items: Vec<StageCtx>) -> Result<Self> {
        check(root)?;
        let rows = (0..items.len()).collect();
        Ok(Cursor {
            pending: vec![(Vec::new(), rows)],
            items,
        })
    }

    /// Each item's draw counter.
    pub fn counters(&self) -> Vec<u64> {
        self.items.iter().map(|c| c.draws).collect()
    }

    /// Each item's context, for the warnings its draws raised.
    pub fn contexts(&mut self) -> &mut [StageCtx] {
        &mut self.items
    }

    /// The items of `rows` that `gate` lets through, each by its own draw.
    pub fn passing(&mut self, gate: &Gate, rows: Vec<usize>) -> Result<Vec<usize>> {
        let mut kept = Vec::with_capacity(rows.len());
        for r in rows {
            if passes(gate, &mut self.items[r])? {
                kept.push(r);
            }
        }
        Ok(kept)
    }

    /// The next stage some item runs, `items` describing the batch as the stages so far left it
    /// and `own` giving a stage's options by its node id (`None`: not comparable).
    pub fn next(
        &mut self,
        root: &Node,
        items: &[ItemDesc<'_>],
        own: &dyn Fn(u32) -> Option<Options>,
    ) -> Result<Option<Next>> {
        if items.len() != self.items.len() {
            return Err(Error::Value(format!(
                "{} item descriptions for a chain of {} items",
                items.len(),
                self.items.len()
            )));
        }
        while let Some((path, mut rows)) = self.pending.pop() {
            let node = at(root, &path);
            if let Some(g) = node.gate() {
                rows = self.passing(g, rows)?;
            }
            if rows.is_empty() {
                continue;
            }
            let child = |i: usize| [path.as_slice(), &[i]].concat();
            match node {
                Node::Compose { children, .. } => {
                    let next = (0..children.len()).rev();
                    self.pending.extend(next.map(|i| (child(i), rows.clone())));
                }
                Node::OneOf {
                    children, weights, ..
                } => {
                    let mut chosen = vec![Vec::new(); children.len()];
                    for r in rows {
                        chosen[self.items[r].choose("OneOf", weights)?].push(r);
                    }
                    let next = chosen.into_iter().enumerate().rev();
                    self.pending.extend(next.map(|(i, rows)| (child(i), rows)));
                }
                Node::Stage { stage, id, .. } => {
                    if let Some(n) = self.stage(stage.as_ref(), (*id, own), rows, items)? {
                        return Ok(Some(n));
                    }
                }
                Node::Python { id } => {
                    return Ok(Some(Next {
                        id: *id,
                        published: Vec::new(),
                        rows,
                        work: Work::Python,
                        once: Vec::new(),
                    }));
                }
            }
        }
        Ok(None)
    }

    fn stage(
        &mut self,
        stage: &dyn Stage,
        (id, own): (u32, &dyn Fn(u32) -> Option<Options>),
        mut rows: Vec<usize>,
        items: &[ItemDesc<'_>],
    ) -> Result<Option<Next>> {
        let mut placed = Vec::new();
        let mut work = match stage.planned() {
            Planned::Refused(why) => return Err(Error::Unsupported(why.into())),
            Planned::Host => Work::Nothing,
            Planned::Batch => Work::Batch(None),
            Planned::PerImage => {
                let images = stage.images(&items[rows[0]]);
                if rows.iter().any(|&r| stage.images(&items[r]) != images) {
                    return Err(Error::Value(UNEVEN.into()));
                }
                let calls = images.into_iter().map(|image| {
                    let options = |&r: &usize| {
                        let own = items[r].image(&image).map(|i| stage.image_options(i));
                        own.unwrap_or_default()
                    };
                    ImageCall {
                        options: rows.iter().map(options).collect(),
                        seeds: None,
                        image,
                    }
                });
                Work::Images {
                    twin: None,
                    calls: calls.collect(),
                }
            }
            Planned::Draws => {
                let mut drawn = Vec::with_capacity(rows.len());
                for &r in &rows {
                    drawn.push((r, stage.draw(&items[r], &mut self.items[r])?));
                }
                drawn.retain(|(_, d)| *d != Drawn::Skip);
                rows = drawn.iter().map(|(r, _)| *r).collect();
                if rows.is_empty() {
                    return Ok(None);
                }
                let split = drawn.into_iter().map(|(_, d)| match d {
                    Drawn::Placed(d, p) => {
                        placed.push(p);
                        *d
                    }
                    d => d,
                });
                stacked(split.collect())?
            }
        };
        let published = if placed.is_empty() {
            let own = rows.iter().map(|&r| stage.publish(&items[r]));
            own.collect::<Result<_>>()?
        } else {
            placed
        };
        let groups = sharing::groups(items, &rows);
        let once = match &mut work {
            Work::Batch(_) => sharing::batch(stage, &items[rows[0]], groups),
            Work::Images { twin, calls } if !groups.is_empty() => {
                let own = twin.map_or_else(|| own(id), |_| Some(Vec::new()));
                sharing::calls(calls, own.as_ref(), &groups)
            }
            _ => Vec::new(),
        };
        let next = Next {
            id,
            published,
            rows,
            work,
            once,
        };
        let idle = match &next.work {
            Work::Nothing => true,
            Work::Images { calls, .. } => calls.is_empty(),
            Work::Batch(_) | Work::Python => false,
        };
        let silent = next.published.iter().all(|p| *p == Published::default());
        Ok((!(idle && silent)).then_some(next))
    }
}

/// The items' draws of one stage as one device call (or one per image).
fn stacked(drawn: Vec<Drawn>) -> Result<Work> {
    let mut keys = Vec::new();
    let mut twin = None;
    let mut calls: Vec<ImageCall> = Vec::new();
    if drawn.contains(&Drawn::Whole) {
        let alike = drawn.iter().all(|d| *d == Drawn::Whole);
        return alike
            .then_some(Work::Batch(None))
            .ok_or_else(|| Error::Value(UNEVEN.into()));
    }
    for (k, d) in drawn.into_iter().enumerate() {
        let images: Vec<(String, Options, Option<u64>)> = match d {
            Drawn::Skip | Drawn::Whole | Drawn::Placed(..) => continue,
            Drawn::Seed(s) => {
                keys.push(s);
                continue;
            }
            Drawn::Seeds(v) => (v.into_iter())
                .map(|(n, s)| (n, Vec::new(), Some(s)))
                .collect(),
            Drawn::Images(v) => v,
            Drawn::Twin { name, images } => {
                twin = Some(name);
                images.into_iter().map(|(n, o)| (n, o, None)).collect()
            }
        };
        if k == 0 {
            calls = (images.iter())
                .map(|(n, _, s)| ImageCall {
                    image: n.clone(),
                    options: Vec::new(),
                    seeds: s.map(|_| Vec::new()),
                })
                .collect();
        }
        if !images
            .iter()
            .map(|i| &i.0)
            .eq(calls.iter().map(|c| &c.image))
        {
            return Err(Error::Value(UNEVEN.into()));
        }
        for (call, (_, options, seed)) in calls.iter_mut().zip(images) {
            call.options.push(options);
            if let (Some(all), Some(s)) = (call.seeds.as_mut(), seed) {
                all.push(s);
            }
        }
    }
    Ok(if keys.is_empty() {
        Work::Images { twin, calls }
    } else {
        Work::Batch(Some(keys))
    })
}
