//! Fixtures shared by the stage and project tests.

use super::stage::{DrawKey, Missing, StageCtx};

/// A context on sample `s` of pass 0 under root `7`; `scope == false` has no draw scope.
pub fn ctx(scope: bool, threads: usize) -> StageCtx {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    StageCtx::new(
        if scope { Ok(key) } else { Err(Missing::Scope) },
        0,
        threads,
    )
}
