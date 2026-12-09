//! The Python mirror of the `sources!` table, `plane_spec/dataset_option_table.py`: each kind's
//! and each old name's options in spec order with whether each is required and its type, then per
//! head stage of its kind the options its row lists as `per_arm`, as `head.<Stage>.<option>` typed
//! by that stage's own `Spec` (the stage may read others, for another mount, that no arm may give),
//! and the kind and member each old name builds. The file is rendered here and only here, so the
//! option lists the Python plan builders know cannot drift from the specs; `tests_option_table`
//! fails on a stale file and rewrites it under `SPECTRAMR_BLESS=1`.

use super::super::sample::args::{Opt, Spec, Ty};
use super::kinds::{ALIASES, Alias};
use super::sources::{SOURCES, Source, listing_of};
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
``DATASET_OPTIONS`` lists the kinds, then each old source name with the options its member reads;
``DATASET_ALIASES`` maps an old name to its kind and the option that fixes its member.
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

fn line(out: &mut String, name: &str, required: bool, t: Ty) {
    let required = if required { "True" } else { "False" };
    let _ = writeln!(out, "        (\"{name}\", {required}, \"{}\"),", ty(t));
}

/// The `head.<Stage>.<option>` options of `r`'s heads: exactly each head's `per_arm`, typed by
/// the stage's spec. A head naming no stage, or a per-arm option its stage does not read, panics
/// (`plan::heads::head_fault` names it first).
fn head_options(r: &Source, stage_spec: StageSpecOf) -> Vec<(String, Opt)> {
    let mut out = Vec::new();
    for h in r.head {
        let spec = stage_spec(h.stage)
            .unwrap_or_else(|| panic!("source {:?} head {:?} names no stage", r.name, h.stage));
        for name in h.per_arm {
            let o = spec
                .options
                .iter()
                .find(|o| o.name == *name)
                .unwrap_or_else(|| {
                    panic!("source {:?} head {:?} reads no {name:?}", r.name, h.stage)
                });
            out.push((format!("head.{}.{name}", h.stage), *o));
        }
    }
    out
}

/// The row a listed name builds: itself, or an alias's kind.
fn row_of<'r>(rows: &'r [Source], aliases: &[Alias], name: &str) -> Option<&'r Source> {
    let kind = aliases
        .iter()
        .find(|a| a.spec.name == name)
        .map_or(name, |a| a.kind);
    rows.iter().find(|r| r.name == kind)
}

/// `name`'s per-arm head options as `(head.<Stage>.<option>, required)`: what `plane_table()`
/// appends to the name's dataset row, so the spec check serves exactly the options this file lists.
pub fn head_listing(name: &str, stage_spec: StageSpecOf) -> Vec<(String, bool)> {
    row_of(SOURCES, ALIASES, name).map_or_else(Vec::new, |r| {
        head_options(r, stage_spec)
            .into_iter()
            .map(|(o, opt)| (o, opt.required))
            .collect()
    })
}

/// The file's text for `rows` and `aliases`.
pub fn render(rows: &[Source], aliases: &[Alias], stage_spec: StageSpecOf) -> String {
    let mut out = String::from(HEAD);
    for (name, options) in listing_of(rows, aliases) {
        let heads =
            row_of(rows, aliases, name).map_or_else(Vec::new, |r| head_options(r, stage_spec));
        if options.is_empty() && heads.is_empty() {
            let _ = writeln!(out, "    \"{name}\": (),");
            continue;
        }
        let _ = writeln!(out, "    \"{name}\": (");
        for (o, required, t) in options {
            line(&mut out, o, required, t);
        }
        for (o, opt) in &heads {
            line(&mut out, o, opt.required, opt.ty);
        }
        out.push_str("    ),\n");
    }
    out.push_str("}\n\nDATASET_ALIASES: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {\n");
    for a in aliases {
        let by = rows
            .iter()
            .find(|r| r.name == a.kind)
            .and_then(|r| match r.make {
                super::sources::Make::By(by) => Some(by.option),
                super::sources::Make::One(_) => None,
            });
        let Some(by) = by else { continue };
        let _ = writeln!(
            out,
            "    \"{}\": (\"{}\", ((\"{by}\", \"{}\"),)),",
            a.spec.name, a.kind, a.member
        );
    }
    out.push_str("}\n");
    out
}
