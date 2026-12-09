//! `plane_spec/dataset_option_table.py` is the `sources!` table rendered: current when it equals
//! the render, and a planted change to a spec (an option dropped, a required flag flipped, a type
//! changed, a source added) makes the comparison name the first line that differs. A row's head
//! stage adds its arm options as `head.<Stage>.<option>`, from the stage's own spec.

use super::super::plan::heads::stage_spec;
use super::super::sample::args::{Spec, Ty};
use super::heads::Head;
use super::options::{COMPUTE, PRECISION, opt, req};
use super::sources::{SOURCES, Source};
use super::sources_py::{PATH, render as render_with};

fn render(rows: &[Source]) -> String {
    render_with(rows, stage_spec)
}

/// The first line where `file` differs from `want`, or `None`.
fn stale(file: &str, want: &str) -> Option<String> {
    let (mut have, mut need) = (file.lines(), want.lines());
    for n in 1.. {
        match (have.next(), need.next()) {
            (None, None) => return None,
            (a, b) if a == b => {}
            (a, b) => return Some(format!("line {n}: file has {a:?}, the table renders {b:?}")),
        }
    }
    None
}

#[test]
fn the_generated_python_table_is_current() {
    let want = render(SOURCES);
    if std::env::var_os("SPECTRAMR_BLESS").is_some() {
        std::fs::write(PATH, &want).unwrap();
        return;
    }
    let file = std::fs::read_to_string(PATH).unwrap_or_else(|e| {
        panic!("{PATH}: {e}; write it with SPECTRAMR_BLESS=1 cargo test -p spectramr_native option_table")
    });
    if let Some(d) = stale(&file, &want) {
        panic!(
            "dataset_option_table.py is stale ({d}); rewrite it with SPECTRAMR_BLESS=1 cargo test -p spectramr_native option_table"
        );
    }
}

static DROPPED: Spec = Spec {
    name: "png_paired",
    options: &[PRECISION],
};
static FLIPPED: Spec = Spec {
    name: "png_paired",
    options: &[PRECISION, opt("compute", COMPUTE.ty)],
};
static RETYPED: Spec = Spec {
    name: "png_paired",
    options: &[req("precision", Ty::Any), COMPUTE],
};

/// `SOURCES` with `png_paired` carrying `spec`.
fn with(spec: &'static Spec) -> Vec<Source> {
    SOURCES
        .iter()
        .map(|s| {
            if s.name == "png_paired" {
                Source { spec, ..*s }
            } else {
                *s
            }
        })
        .collect()
}

#[test]
fn a_change_to_a_spec_makes_the_file_stale() {
    let file = render(SOURCES);
    for planted in [&DROPPED, &FLIPPED, &RETYPED] {
        let want = render(&with(planted));
        assert!(
            stale(&file, &want).is_some(),
            "{planted:?} left the render unchanged"
        );
    }
    assert_eq!(stale(&file, &render(SOURCES)), None);
}

static VALUES: Spec = Spec {
    name: "png_paired",
    options: &[opt("f", Ty::Float), opt("n", Ty::Ints)],
};
static RESOURCES: [Spec; 4] = [
    Spec {
        name: "png_paired",
        options: &[opt("a", Ty::ArrayList)],
    },
    Spec {
        name: "png_paired",
        options: &[opt("a", Ty::Array)],
    },
    Spec {
        name: "png_paired",
        options: &[opt("a", Ty::Arrays)],
    },
    Spec {
        name: "png_paired",
        options: &[opt("a", Ty::Core)],
    },
];

#[test]
fn a_float_and_an_int_list_render_and_a_stage_resource_is_refused_by_name() {
    let text = render(&with(&VALUES));
    assert!(text.contains("(\"f\", False, \"float\"),"), "{text}");
    assert!(text.contains("(\"n\", False, \"ints\"),"), "{text}");
    for planted in &RESOURCES {
        let refused = std::panic::catch_unwind(|| render(&with(planted)));
        assert!(refused.is_err(), "{planted:?} rendered as a dataset option");
    }
}

#[test]
fn a_source_added_to_the_table_makes_the_file_stale() {
    let file = render(SOURCES);
    let mut longer = SOURCES.to_vec();
    longer.push(Source {
        name: "extra",
        ..SOURCES[0]
    });
    assert!(stale(&file, &render(&longer)).is_some());
}

#[test]
fn a_row_with_a_head_lists_its_stage_options_and_only_fastmri_declares_one() {
    let headed: Vec<(&str, &str)> = SOURCES
        .iter()
        .flat_map(|s| s.head.iter().map(move |h| (s.name, h.stage)))
        .collect();
    assert_eq!(
        headed,
        [("universal_fastmri_h5", "CoilCombineTransform")],
        "update this test: the rows declaring a head changed"
    );
    let real = render(SOURCES);
    assert!(
        real.contains("(\"head.CoilCombineTransform.method\", True, \"text\"),"),
        "{real}"
    );
    // Pinned (`mount`) and mapped (`precision_mode`) options are not per-arm options.
    assert!(!real.contains("head.CoilCombineTransform.mount"), "{real}");
    assert!(
        !real.contains("head.CoilCombineTransform.precision_mode"),
        "{real}"
    );
    let headed: Vec<Source> = SOURCES
        .iter()
        .map(|s| {
            if s.name == "png_paired" {
                Source {
                    head: &[Head {
                        stage: "ZNormalization",
                        fixed: &[],
                        options: &[("masked", "precision")],
                    }],
                    ..*s
                }
            } else {
                *s
            }
        })
        .collect();
    let text = render(&headed);
    assert!(
        text.contains("(\"head.ZNormalization.include\", True, \"texts?\"),"),
        "{text}"
    );
    assert!(
        text.contains("(\"head.ZNormalization.exclude\", True, \"texts?\"),"),
        "{text}"
    );
    // `masked` the row maps from an index option; `masks` is a resource a call carries.
    assert!(!text.contains("head.ZNormalization.masked"), "{text}");
    assert!(!text.contains("head.ZNormalization.masks"), "{text}");
    assert!(stale(&render(SOURCES), &text).is_some());
}
