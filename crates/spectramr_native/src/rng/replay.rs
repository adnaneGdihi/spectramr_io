//! The replay store of a draw scope: values a caller injects for the draws of an operation, keyed
//! by `(op, role)`, which the operation reads instead of drawing. Injection checks the key against
//! the table of replayable draws; a value the call never consumes is refused by name at its end.

use super::super::core::meta::Meta;
use super::super::core::refusal::Refusal;
use super::super::core::refusal_replay::ReplayFault;

/// The replayable draws: per operation, the roles it reads from the store.
pub type Legal = &'static [(&'static str, &'static [&'static str])];

/// What the binding accepts. Empty until a stage reads its draws through the store.
pub const REPLAYABLE: Legal = &[];

#[derive(Clone, Debug)]
struct Slot {
    op: String,
    role: String,
    value: Meta,
    used: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Replay {
    legal: Legal,
    slots: Vec<Slot>,
}

impl Replay {
    pub fn new(legal: Legal) -> Self {
        Replay {
            legal,
            slots: Vec::new(),
        }
    }

    /// Inject `value` for draw `role` of `op`: refused when the key is not replayable or is
    /// already given.
    pub fn inject(&mut self, op: &str, role: &str, value: Meta) -> Result<(), Refusal> {
        let Some((_, roles)) = self.legal.iter().find(|(o, _)| *o == op) else {
            let legal = owned(self.legal.iter().map(|(o, _)| *o));
            return Err(fault(ReplayFault::UnknownOp {
                op: op.to_owned(),
                role: role.to_owned(),
                legal,
            }));
        };
        if !roles.contains(&role) {
            let legal = owned(roles.iter().copied());
            return Err(fault(ReplayFault::UnknownRole {
                op: op.to_owned(),
                role: role.to_owned(),
                legal,
            }));
        }
        if self.slots.iter().any(|s| s.op == op && s.role == role) {
            return Err(fault(ReplayFault::Duplicate {
                op: op.to_owned(),
                role: role.to_owned(),
            }));
        }
        self.slots.push(Slot {
            op: op.to_owned(),
            role: role.to_owned(),
            value,
            used: false,
        });
        Ok(())
    }

    /// The injected value of `(op, role)`, once: marked consumed; a second ask is refused.
    pub(super) fn take(&mut self, op: &str, role: &str) -> Result<Option<&Meta>, Refusal> {
        let Some(s) = self.slots.iter_mut().find(|s| s.op == op && s.role == role) else {
            return Ok(None);
        };
        if s.used {
            return Err(fault(ReplayFault::Reused {
                op: op.to_owned(),
                role: role.to_owned(),
            }));
        }
        s.used = true;
        Ok(Some(&s.value))
    }

    /// Refuses, naming each, the injected values nobody consumed.
    pub fn check_consumed(&self) -> Result<(), Refusal> {
        let names: Vec<(String, String)> = self
            .slots
            .iter()
            .filter(|s| !s.used)
            .map(|s| (s.op.clone(), s.role.clone()))
            .collect();
        if names.is_empty() {
            return Ok(());
        }
        Err(fault(ReplayFault::Unconsumed { names }))
    }
}

fn owned<'a>(names: impl Iterator<Item = &'a str>) -> Vec<String> {
    names.map(str::to_owned).collect()
}

fn fault(f: ReplayFault) -> Refusal {
    Refusal::Replay(f)
}
