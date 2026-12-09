//! The Python mirror of the `sources!` table, `plane_spec/dataset_option_table.py`: each source's
//! options in spec order with whether each is required and its type. The file is rendered here and
//! only here, so the option lists the Python plan builders know cannot drift from the specs;
//! `tests_option_table` fails on a stale file and rewrites it under `SPECTRAMR_BLESS=1`.

use super::super::sample::args::Ty;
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

/// The file's text for `rows`.
pub fn render(rows: &[Source]) -> String {
    let mut out = String::from(HEAD);
    for r in rows {
        if r.spec.options.is_empty() {
            let _ = writeln!(out, "    \"{}\": (),", r.name);
            continue;
        }
        let _ = writeln!(out, "    \"{}\": (", r.name);
        for o in r.spec.options {
            let required = if o.required { "True" } else { "False" };
            let _ = writeln!(
                out,
                "        (\"{}\", {required}, \"{}\"),",
                o.name,
                ty(o.ty)
            );
        }
        out.push_str("    ),\n");
    }
    out.push_str("}\n");
    out
}
