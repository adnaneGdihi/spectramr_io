//! Why an injected draw is refused: the replay store's faults, each naming the draw.

use super::names::List;
use std::fmt;

/// A fault of the replay store, by `op` and `role`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayFault {
    /// `op` is not an operation that replays draws.
    UnknownOp {
        op: String,
        role: String,
        legal: Vec<String>,
    },
    /// `op` replays draws, `role` is not one of them.
    UnknownRole {
        op: String,
        role: String,
        legal: Vec<String>,
    },
    /// `(op, role)` is injected twice.
    Duplicate { op: String, role: String },
    /// `(op, role)` is asked for again after its value was consumed.
    Reused { op: String, role: String },
    /// Injected values the call never consumed, as `(op, role)`.
    Unconsumed { names: Vec<(String, String)> },
    /// `(op, role)` holds a value its stage cannot read as `want`.
    WrongType {
        op: String,
        role: String,
        want: String,
    },
}

impl fmt::Display for ReplayFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReplayFault::UnknownOp { op, role, legal } => write!(
                f,
                "injected draw {op}.{role}: {op:?} is not an operation that replays draws (legal: {})",
                List::Brackets.render(legal)
            ),
            ReplayFault::UnknownRole { op, role, legal } => write!(
                f,
                "injected draw {op}.{role}: {role:?} is not a replayable draw of {op} (legal: {})",
                List::Brackets.render(legal)
            ),
            ReplayFault::Duplicate { op, role } => {
                write!(f, "injected draw {op}.{role} is given twice")
            }
            ReplayFault::Reused { op, role } => {
                write!(
                    f,
                    "injected draw {op}.{role} was already consumed by the call"
                )
            }
            ReplayFault::Unconsumed { names } => {
                let all: Vec<String> = names.iter().map(|(o, r)| format!("{o}.{r}")).collect();
                write!(
                    f,
                    "injected draw(s) {} not consumed by the call",
                    all.join(", ")
                )
            }
            ReplayFault::WrongType { op, role, want } => {
                write!(f, "injected draw {op}.{role} is not {want}")
            }
        }
    }
}
