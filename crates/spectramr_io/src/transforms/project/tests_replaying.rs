//! A stage whose owner draws are injected into each call's replay store, as the binding passes
//! `replay={op: {role: value}}`; shared by the stage tests that check parity given those draws.

use super::super::super::core::error::Result;
use super::super::super::core::meta::Meta;
use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::super::sample::subject::Subject;
use super::super::stage::{Stage, StageCtx};

/// `stage` with `(op, role, value)` replayed into every call (none: the native draws).
pub(super) struct Replaying<S>(pub S, pub Vec<(&'static str, &'static str, Meta)>);

impl<S: Stage> Stage for Replaying<S> {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if !self.1.is_empty() {
            let mut r = Replay::new(REPLAYABLE);
            for (op, role, v) in &self.1 {
                r.inject(op, role, v.clone())?;
            }
            ctx.scope.replay = r;
        }
        self.0.apply(s, ctx)
    }
}

/// A 1-D float array of `v`, float32 or float64.
pub(super) fn array(v: Vec<f64>, f32: bool) -> Meta {
    Meta::Floats {
        shape: vec![v.len()],
        values: v,
        f32,
    }
}
