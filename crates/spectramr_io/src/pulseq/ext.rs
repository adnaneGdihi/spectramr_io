//! `[EXTENSIONS]`: only the label extensions are read; every other one is refused by name.
//! Labels are reported per ADC event and never used for k, b, TE or TR.

use super::lines::Line;
use crate::core::error::{Error, Result};
use std::collections::{BTreeMap, HashMap};

pub(super) const SUPPORTED: [&str; 2] = ["LABELSET", "LABELINC"];

#[derive(Clone, Debug)]
pub(super) struct Label {
    pub increment: bool,
    pub value: i64,
    pub name: String,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Extensions {
    /// list id -> (type, ref, next)
    list: HashMap<u64, (u64, u64, u64)>,
    /// (type, ref) -> label action
    labels: HashMap<(u64, u64), Label>,
}

impl Extensions {
    pub fn parse(lines: &[Line<'_>]) -> Result<Self> {
        let mut out = Self::default();
        let mut spec: Option<(u64, bool)> = None;
        for l in lines {
            let f = l.fields();
            if f[0] == "extension" {
                let f = l.exactly(3, "an extension specification")?;
                if !SUPPORTED.contains(&f[1]) {
                    return Err(Error::Unsupported(format!(
                        "pulseq line {}: extension {} is not supported (only {SUPPORTED:?})",
                        l.no, f[1]
                    )));
                }
                spec = Some((l.int(f[2])?, f[1] == "LABELINC"));
            } else if let Some((ty, increment)) = spec {
                let f = l.exactly(3, "a label")?;
                let value = f[1]
                    .parse::<i64>()
                    .map_err(|_| l.err(format!("label value {:?}", f[1])))?;
                let label = Label {
                    increment,
                    value,
                    name: f[2].to_owned(),
                };
                out.labels.insert((ty, l.int(f[0])?), label);
            } else {
                let f = l.exactly(4, "an extension list entry")?;
                let v: Vec<u64> = f.iter().map(|s| l.int(s)).collect::<Result<_>>()?;
                out.list.insert(v[0], (v[1], v[2], v[3]));
            }
        }
        Ok(out)
    }

    /// Apply the chain starting at `id` to `state`; `Err` holds what is missing.
    pub fn apply(
        &self,
        mut id: u64,
        state: &mut BTreeMap<String, i64>,
    ) -> std::result::Result<(), String> {
        let mut steps = 0;
        while id != 0 {
            let &(ty, reference, next) = self
                .list
                .get(&id)
                .ok_or_else(|| format!("extension list entry {id} is not defined"))?;
            let label = self.labels.get(&(ty, reference)).ok_or_else(|| {
                format!("extension type {ty} ref {reference} has no label specification")
            })?;
            let v = state.entry(label.name.clone()).or_insert(0);
            *v = if label.increment {
                v.saturating_add(label.value)
            } else {
                label.value
            };
            steps += 1;
            if steps > self.list.len() {
                return Err("extension list is cyclic".into());
            }
            id = next;
        }
        Ok(())
    }
}
