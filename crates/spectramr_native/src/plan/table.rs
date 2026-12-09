//! `plane_table()`: what the plane serves, one row per `(area, kind)`, read from the registry
//! each area already decides with (no second list). Areas with no registry are absent; the
//! README lists them as not yet listed.

use super::super::collate::STRATEGIES;
use super::super::core::publish::FORMATS;
use super::super::datasets::family;
use super::super::degrade::{self, Status as DegradeStatus};
use super::super::masks::family::GEOMETRIES;
use super::super::transforms::stage_kinds::{ALIASES, PYTHON_STEPS, STAGES, TREES};
use super::rules::rules;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Served,
    PythonStep,
    Planned,
    Refused,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Served => "served",
            Status::PythonStep => "python_step",
            Status::Planned => "planned",
            Status::Refused => "refused",
        }
    }

    pub fn serves(self) -> bool {
        matches!(self, Status::Served | Status::PythonStep)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub area: &'static str,
    pub kind: String,
    pub status: Status,
    /// The option names (a rule's: its values); None when the area reads them at run time.
    pub options: Option<Vec<String>>,
    /// The options a served kind requires; each must be given.
    pub required: Vec<String>,
    /// Why a planned or refused row is not served.
    pub reason: Option<String>,
}

fn served(area: &'static str, kind: &str, options: Option<Vec<String>>) -> Row {
    Row {
        area,
        kind: kind.to_owned(),
        status: Status::Served,
        options,
        required: Vec::new(),
        reason: None,
    }
}

fn owned(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| (*s).to_owned()).collect()
}

/// Every row, grouped by area in a fixed order.
pub fn plane_table() -> Vec<Row> {
    let mut out = Vec::new();
    for s in STRATEGIES {
        out.push(served("collate", s, None));
    }
    for f in family::names() {
        let spec = family::spec(f).expect("a registered family declares its options");
        out.push(Row {
            options: Some(spec.names().into_iter().map(str::to_owned).collect()),
            required: spec
                .options
                .iter()
                .filter(|o| o.required)
                .map(|o| o.name.to_owned())
                .collect(),
            ..served("dataset", f, None)
        });
    }
    for f in family::names() {
        for h in family::head(f).expect("a registered family declares its heads") {
            // Mapped index options by name, pinned ones as `option=value`.
            let mut mapped: Vec<String> = h.options.iter().map(|o| o.1.to_owned()).collect();
            mapped.extend(h.fixed.iter().map(|(k, v)| format!("{k}={}", v.repr())));
            out.push(served("head", &format!("{f}/{}", h.stage), Some(mapped)));
        }
    }
    for l in degrade::listing() {
        let status = match l.status {
            DegradeStatus::Ported => Status::Served,
            DegradeStatus::Planned(_) => Status::Planned,
            DegradeStatus::Refused => Status::Refused,
        };
        out.push(Row {
            area: "degrade",
            kind: format!("{}/{}", l.source.label(), l.name),
            status,
            options: Some(owned(l.opts)),
            required: Vec::new(),
            reason: l.reason,
        });
    }
    for (name, _) in GEOMETRIES {
        out.push(served("mask", name, None));
    }
    for r in rules() {
        out.push(served("rule", r.id, Some(r.choices)));
    }
    for r in STAGES {
        let names = r.spec.map(|s| s.names());
        out.push(served("stage", r.name, names.as_deref().map(owned)));
    }
    for (alias, _) in ALIASES {
        out.push(served("stage", alias, None));
    }
    for name in TREES {
        out.push(served("stage", name, None));
    }
    for name in PYTHON_STEPS {
        out.push(Row {
            status: Status::PythonStep,
            ..served("stage", name, None)
        });
    }
    for name in FORMATS {
        out.push(served("writer", name, None));
    }
    out
}
