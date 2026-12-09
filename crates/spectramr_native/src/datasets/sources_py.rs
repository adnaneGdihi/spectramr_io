//! The Python mirror of the `sources!` table, `plane_spec/dataset_option_table.py`: each source's
//! options in spec order with whether each is required and its type, then per declared head stage
//! the options an arm gives it, as `head.<Stage>.<option>` from that stage's own `Spec` (an option
//! the row maps from an index option or pins, and a resource a call carries, is no arm's to give). The file
//! is rendered here and only here, so the option lists the Python plan builders know cannot drift
//! from the specs; `tests_option_table` fails on a stale file and rewrites it under `SPECTRAMR_BLESS=1`.

use super::super::sample::args::{Opt, Spec, Ty};
use super::sources::Source;
use std::fmt::Write;

/// The generated file, from the crate directory.
pub const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../src/spectramr/data/plane_spec/dataset_option_table.py"
);

const HEAD: &str = r#""""The options each Rust dataset source reads, as ``(name, required, type)`` in spec order.

Generated from the ``sources!`` table (``native/crates/spectramr_native/src/datasets/sources.rs``);
do not edit. A change to a spec fails ``datasets::tests_option_table`` until this file is rewritten
with ``SPECTRAMR_BLESS=1 cargo test -p spectramr_native option_table``. A type is ``any``, ``bool``,
``int``, ``number``, ``float``, ``ints``, ``text``, ``texts``, or one of them followed by ``?`` for ``None``-able.
Native-free on purpose: the plan builders import it without loading the extension.
"""

from __future__ import annotations

DATASET_OPTIONS: dict[str, tuple[tuple[str, bool, str], ...]] = {
"#;

fn ty(t: Ty) -> String {
    match t {
        Ty::Any => "any".into(),
        Ty::Bool => "bool".into(),
        Ty::Int => "int".into(),
        Ty::Number => "number".into(),
        Ty::Float => "float".into(),
        Ty::Ints => "ints".into(),
        Ty::Text => "text".into(),
        Ty::Texts => "texts".into(),
        Ty::Maybe(inner) => format!("{}?", ty(*inner)),
        Ty::Array | Ty::Arrays | Ty::ArrayList | Ty::Core => {
            panic!("a dataset option is a value, and {t:?} is a stage resource")
        }
    }
}

/// A stage's spec by name; `datasets/` names no stage, so the caller resolves it (`plan::heads`).
pub type StageSpecOf = fn(&str) -> Option<&'static Spec>;

fn line(out: &mut String, name: &str, o: &Opt) {
    let required = if o.required { "True" } else { "False" };
    let _ = writeln!(out, "        (\"{name}\", {required}, \"{}\"),", ty(o.ty));
}

fn resource(t: Ty) -> bool {
    match t {
        Ty::Array | Ty::Arrays | Ty::ArrayList | Ty::Core => true,
        Ty::Maybe(inner) => resource(*inner),
        Ty::Any | Ty::Bool | Ty::Int | Ty::Number | Ty::Float | Ty::Ints | Ty::Text | Ty::Texts => {
            false
        }
    }
}

/// The `head.<Stage>.<option>` options of `r`'s heads; a head naming no stage panics.
fn head_options(r: &Source, stage_spec: StageSpecOf) -> Vec<(String, Opt)> {
    let mut out = Vec::new();
    for h in r.head {
        let spec = stage_spec(h.stage)
            .unwrap_or_else(|| panic!("source {:?} head {:?} names no stage", r.name, h.stage));
        for o in spec.options {
            let pinned = h.fixed.iter().any(|(own, _)| *own == o.name);
            if pinned || h.options.iter().any(|(own, _)| *own == o.name) || resource(o.ty) {
                continue;
            }
            out.push((format!("head.{}.{}", h.stage, o.name), *o));
        }
    }
    out
}

/// The file's text for `rows`.
pub fn render(rows: &[Source], stage_spec: StageSpecOf) -> String {
    let mut out = String::from(HEAD);
    for r in rows {
        let heads = head_options(r, stage_spec);
        if r.spec.options.is_empty() && heads.is_empty() {
            let _ = writeln!(out, "    \"{}\": (),", r.name);
            continue;
        }
        let _ = writeln!(out, "    \"{}\": (", r.name);
        for o in r.spec.options {
            line(&mut out, o.name, o);
        }
        for (name, o) in &heads {
            line(&mut out, name, o);
        }
        out.push_str("    ),\n");
    }
    out.push_str("}\n");
    out
}
