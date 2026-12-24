//! `Node`: a `Compose`/`OneOf` tree of stages and Python steps, run on one subject.
//!
//! A node's gate is the protocol's probability: `p <= 0` skips, `0 < p < 1` draws
//! `"<name>.p"` from the subject's stream and skips when the draw exceeds `p`. A stage node then
//! runs its stage and, when it records, appends its own history entry (a random stage records its
//! twin inside `apply`). `OneOf` draws `"OneOf"` over its weights. A Python step is the host's:
//! the binding takes the GIL, hands the subject over and lifts the result back. The subject is
//! the host's, so a Python step may replace it. Peak memory: the stages' (no buffer of its own).

use super::super::super::core::error::Result;
use super::super::super::sample::subject::Subject;
use super::{Planned, Stage, StageCtx};

/// The probability gate of a node (`p`, and the class name its draw is keyed by).
#[derive(Clone, Debug)]
pub struct Gate {
    pub p: f64,
    pub name: String,
}

pub enum Node {
    /// `records`: append `(name, [])` after the stage (a deterministic transform's own entry).
    Stage {
        gate: Gate,
        stage: Box<dyn Stage>,
        records: bool,
        id: u32,
    },
    Compose {
        gate: Gate,
        children: Vec<Node>,
    },
    OneOf {
        gate: Gate,
        children: Vec<Node>,
        weights: Vec<f64>,
    },
    /// A transform only Python can run; its gate is its own (`_plane_call_owned`).
    Python {
        id: u32,
    },
}

/// What a chain runs on: the subject, and the Python steps it cannot run itself.
pub trait Host {
    fn subject(&mut self) -> &mut Subject<'static>;
    fn python(&mut self, id: u32, ctx: &mut StageCtx) -> Result<()>;
}

impl Node {
    pub fn gate(&self) -> Option<&Gate> {
        match self {
            Node::Stage { gate, .. } | Node::Compose { gate, .. } | Node::OneOf { gate, .. } => {
                Some(gate)
            }
            Node::Python { .. } => None,
        }
    }

    /// True when every node below runs in Rust (the GIL is never needed).
    pub fn is_native(&self) -> bool {
        match self {
            Node::Stage { .. } => true,
            Node::Compose { children, .. } | Node::OneOf { children, .. } => {
                children.iter().all(Node::is_native)
            }
            Node::Python { .. } => false,
        }
    }

    /// The gate, then the node (`TransformCore._plane_call_owned`).
    pub fn run(&self, host: &mut dyn Host, ctx: &mut StageCtx) -> Result<()> {
        if let Some(g) = self.gate()
            && !passes(g, ctx)?
        {
            return Ok(());
        }
        self.apply(host, ctx)
    }

    /// The node without its gate (`apply_transform`, after the caller's gate passed).
    pub fn apply(&self, host: &mut dyn Host, ctx: &mut StageCtx) -> Result<()> {
        match self {
            Node::Stage {
                gate,
                stage,
                records,
                id,
            } => {
                let before = host.subject().history().len();
                let drawn = ctx.draws;
                stage.apply(host.subject(), ctx)?;
                debug_assert!(
                    ctx.draws == drawn
                        || matches!(stage.planned(), Planned::Draws | Planned::Refused(_)),
                    "{} drew from the counter and its `planned` does not say so",
                    gate.name
                );
                if *records {
                    host.subject().add_stage(&gate.name, Vec::new());
                }
                let added = host.subject().history().len() - before;
                ctx.owners.extend(std::iter::repeat_n(*id, added));
                Ok(())
            }
            Node::Compose { children, .. } => {
                for c in children {
                    c.run(host, ctx)?;
                }
                Ok(())
            }
            Node::OneOf {
                children, weights, ..
            } => {
                let k = ctx.choose("OneOf", weights)?;
                children[k].run(host, ctx)
            }
            Node::Python { id } => host.python(*id, ctx),
        }
    }
}

/// Whether a node with gate `g` runs: `p >= 1` always, `p <= 0` never, else one draw.
pub fn passes(g: &Gate, ctx: &mut StageCtx) -> Result<bool> {
    if g.p <= 0.0 {
        return Ok(false);
    }
    if g.p < 1.0 {
        let u = ctx.uniform(&format!("{}.p", g.name), 1, 0.0, 1.0)?[0];
        return Ok(u <= g.p);
    }
    Ok(true)
}
