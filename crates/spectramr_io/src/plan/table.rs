//! `plane_table()`: what the plane serves, one row per `(area, kind)`, read from the registry
//! each area already decides with (no second list). Areas with no registry are absent; the
//! README lists them as not yet listed.

use super::super::collate::STRATEGIES;
use super::super::core::publish::{FORMATS, OUTPUT_FORMATS, OUTPUT_OPTIONS};
use super::super::datasets::kinds::Member;
use super::super::datasets::{sources, sources_py};
use super::super::degrade::{self, Status as DegradeStatus};
use super::super::masks::family::GEOMETRIES;
use super::super::transforms::stage_kinds::{ALIASES, PYTHON_STEPS, STAGES, TREES};
use super::rules::rules;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Served,
    PythonStep,
    Refused,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Served => "served",
            Status::PythonStep => "python_step",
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
    /// What a kind of several members requires beyond `required`, by member.
    pub members: Option<Members>,
    /// Why a refused row is not served.
    pub reason: Option<String>,
}

/// The option that picks a kind's member, and `(its value, the options that member requires)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Members {
    pub option: &'static str,
    pub required: Vec<(&'static str, Vec<&'static str>)>,
}

impl Members {
    /// What is wrong with `given` as `(option, why)`: a picked member the kind lacks, or an option
    /// the member requires left out, which its family would refuse only when an index opens.
    pub fn fault(&self, given: &[(String, Option<String>)]) -> Option<(&'static str, String)> {
        let find = |name: &str| given.iter().find(|o| o.0 == name);
        let picked = find(self.option).and_then(|o| o.1.as_deref());
        let Some((value, required)) = self.required.iter().find(|r| Some(r.0) == picked) else {
            let served: Vec<&str> = self.required.iter().map(|r| r.0).collect();
            let why = format!("{picked:?} is not served; served: {served:?}");
            return Some((self.option, why));
        };
        let missing = required.iter().find(|r| find(r).is_none())?;
        let why = format!("required option missing under {}={value:?}", self.option);
        Some((missing, why))
    }
}

fn members(source: &str) -> Option<Members> {
    let by = sources::by(source).expect("a listed source resolves")?;
    let required = |m: &Member| m.options.iter().filter(|o| o.1).map(|o| o.0).collect();
    Some(Members {
        option: by.option,
        required: by.members.iter().map(|m| (m.value, required(m))).collect(),
    })
}

fn served(area: &'static str, kind: &str, options: Option<Vec<String>>) -> Row {
    Row {
        area,
        kind: kind.to_owned(),
        status: Status::Served,
        options,
        required: Vec::new(),
        members: None,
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
    for (f, options) in sources::listing() {
        let mut listed: Vec<(String, bool)> =
            options.iter().map(|o| (o.0.to_owned(), o.1)).collect();
        listed.extend(sources_py::head_listing(f, super::heads::stage_spec));
        out.push(Row {
            required: listed.iter().filter(|o| o.1).map(|o| o.0.clone()).collect(),
            options: Some(listed.into_iter().map(|o| o.0).collect()),
            members: members(f),
            ..served("dataset", f, None)
        });
    }
    // Kinds and aliases alike: an alias runs its kind's heads.
    for (f, _) in sources::listing() {
        let heads = sources::head(f).expect("a listed source resolves");
        for h in heads.iter() {
            // Mapped index options by name, pinned ones as `option=value`.
            let mut mapped: Vec<String> = h.options.iter().map(|o| o.1.to_owned()).collect();
            mapped.extend(h.fixed.iter().map(|(k, v)| format!("{k}={}", v.repr())));
            // A stage a row repeats over disjoint members is named with its member.
            let kind = match h.member {
                Some(m) if heads.iter().filter(|o| o.stage == h.stage).count() > 1 => {
                    format!("{f}/{}@{m}", h.stage)
                }
                _ => format!("{f}/{}", h.stage),
            };
            out.push(served("head", &kind, Some(mapped)));
        }
    }
    for l in degrade::listing() {
        let status = match l.status {
            DegradeStatus::Ported => Status::Served,
            DegradeStatus::Refused => Status::Refused,
        };
        out.push(Row {
            area: "degrade",
            kind: format!("{}/{}", l.source.label(), l.name),
            status,
            options: Some(owned(&l.opts)),
            required: Vec::new(),
            members: None,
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
    for (name, options) in PYTHON_STEPS {
        let listed = (!options.is_empty()).then(|| owned(options));
        out.push(Row {
            status: Status::PythonStep,
            ..served("stage", name, listed)
        });
    }
    for name in FORMATS {
        // An encoder-only format takes no spec option, so a writer naming it with one is refused.
        let output = OUTPUT_FORMATS.contains(&name);
        let options = if output {
            owned(&OUTPUT_OPTIONS)
        } else {
            Vec::new()
        };
        out.push(served("writer", name, Some(options)));
    }
    out
}
