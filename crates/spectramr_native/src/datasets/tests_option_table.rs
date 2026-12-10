//! `plane_spec/dataset_option_table.py` is the `sources!` table rendered: current when it equals
//! the render, and a planted change to a spec (an option dropped, a required flag flipped, a type
//! changed, a source added) makes the comparison name the first line that differs. A row's head
//! stage adds exactly its `per_arm` options as `head.<Stage>.<option>`, typed by the stage's spec.

use super::super::plan::heads::stage_spec;
use super::super::sample::args::{Spec, Ty};
use super::heads::Head;
use super::kinds::{ALIASES, Alias};
use super::options::{COMPUTE, PRECISION, opt, req};
use super::sources::{SOURCES, Source};
use super::sources_py::{PATH, render as render_with};

fn render(rows: &[Source], aliases: &[Alias]) -> String {
    render_with(rows, aliases, stage_spec)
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
    let want = render(SOURCES, ALIASES);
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
    let file = render(SOURCES, ALIASES);
    for planted in [&DROPPED, &FLIPPED, &RETYPED] {
        let want = render(&with(planted), ALIASES);
        assert!(
            stale(&file, &want).is_some(),
            "{planted:?} left the render unchanged"
        );
    }
    assert_eq!(stale(&file, &render(SOURCES, ALIASES)), None);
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
    let text = render(&with(&VALUES), ALIASES);
    assert!(text.contains("(\"f\", False, \"float\"),"), "{text}");
    assert!(text.contains("(\"n\", False, \"ints\"),"), "{text}");
    for planted in &RESOURCES {
        let refused = std::panic::catch_unwind(|| render(&with(planted), ALIASES));
        assert!(refused.is_err(), "{planted:?} rendered as a dataset option");
    }
}

#[test]
fn a_source_added_to_the_table_makes_the_file_stale() {
    let file = render(SOURCES, ALIASES);
    let mut longer = SOURCES.to_vec();
    longer.push(Source {
        name: "extra",
        ..SOURCES[0]
    });
    assert!(stale(&file, &render(&longer, ALIASES)).is_some());
}

/// The lines `render` gives `name`, up to its closing `),`.
fn section<'t>(text: &'t str, name: &str) -> &'t str {
    let start = text
        .find(&format!("    \"{name}\": ("))
        .unwrap_or_else(|| panic!("{name} is not listed"));
    let end = text[start..]
        .find("    ),")
        .map_or(text.len(), |e| start + e);
    &text[start..end]
}

#[test]
fn a_kind_with_a_head_lists_its_stage_options_and_so_does_each_of_its_aliases() {
    let headed: Vec<Source> = SOURCES
        .iter()
        .map(|s| {
            if s.name == "volume" {
                Source {
                    head: &[Head {
                        stage: "ZNormalization",
                        fixed: &[],
                        options: &[("masked", "precision")],
                        per_arm: &["include"],
                        member: None,
                    }],
                    ..*s
                }
            } else {
                *s
            }
        })
        .collect();
    let text = render(&headed, ALIASES);
    let include = "(\"head.ZNormalization.include\", True, \"texts?\"),";
    let aliases: Vec<&str> = ALIASES
        .iter()
        .filter(|a| a.kind == "volume")
        .map(|a| a.spec.name)
        .collect();
    assert!(aliases.contains(&"bids_paired"));
    for name in std::iter::once("volume").chain(aliases) {
        let lines = section(&text, name);
        assert!(lines.contains(include), "{name}: {lines}");
        // Exactly `per_arm`: the stage also reads these, and no arm may give them.
        for other in ["exclude", "masked", "masks"] {
            let line = format!("head.ZNormalization.{other}");
            assert!(!lines.contains(&line), "{name}: {lines}");
        }
    }
    // A kind without the head, and its aliases, list none.
    assert!(!section(&text, "m4raw_repetition").contains("head."));
    assert!(stale(&render(SOURCES, ALIASES), &text).is_some());
}

#[test]
fn the_headed_rows_are_pinned_and_fastmris_aliases_list_the_same_options() {
    let headed: Vec<(&str, &str)> = SOURCES
        .iter()
        .flat_map(|s| s.head.iter().map(move |h| (s.name, h.stage)))
        .collect();
    assert_eq!(
        headed,
        [
            ("universal_fastmri_h5", "CoilCombineTransform"),
            ("m4raw_group", "RepetitionAverage"),
            ("m4raw_group", "RepetitionRegister"),
            ("m4raw_group", "RepetitionTarget"),
            ("m4raw_group", "FederatedPair"),
            ("m4raw_group", "RepetitionLayout"),
            ("m4raw_group", "CoilCombineTransform"),
            ("m4raw_group", "CoilCombineTransform"),
            ("m4raw_group", "ConcatRole"),
            ("m4raw_group", "ContrastViews"),
            ("m4raw_group", "AcquiredNoisePower"),
            ("m4raw_group", "RepetitionRegister"),
            ("m4raw_group", "CoilCombineTransform"),
            ("m4raw_group", "ConcatRole"),
            ("png_paired", "FixedScale"),
            ("bart_kspace", "CoilCombineTransform"),
            ("bart_kspace", "SlabToChannel"),
            ("bart_kspace", "DoubleAngleB1"),
            ("bart_kspace_radial", "NufftAdjointRecon"),
            ("bart_kspace_radial", "B0FromEcho"),
            ("bart_kspace_radial", "CoilCombineTransform"),
            ("ismrmrd", "NufftAdjointRecon"),
            ("ismrmrd", "CoilCombineTransform"),
            ("fmri_volume", "CentredFit"),
            ("quantitative", "UnitRange"),
            ("quantitative", "ConcatRole"),
        ],
        "update this test: the rows declaring a head changed"
    );
    let real = render(SOURCES, ALIASES);
    let radial = section(&real, "bart_kspace_radial");
    for listed in [
        "NufftAdjointRecon.density_compensation\", True,",
        "B0FromEcho.delta_te\", True,",
    ] {
        assert!(radial.contains(&format!("(\"head.{listed}")), "{radial}");
    }
    // The golden-angle trajectory is pinned at scale 1: no arm gives it.
    assert!(!radial.contains("trajectory_scale"), "{radial}");
    let ismrmrd = section(&real, "ismrmrd");
    assert!(
        ismrmrd.contains("(\"head.NufftAdjointRecon.density_compensation\", True,"),
        "{ismrmrd}"
    );
    assert!(
        !ismrmrd.contains("head.NufftAdjointRecon.trajectory_scale"),
        "{ismrmrd}"
    );
    assert!(!ismrmrd.contains("head.CoilCombineTransform."), "{ismrmrd}");
    let names = std::iter::once("universal_fastmri_h5").chain(
        ALIASES
            .iter()
            .filter(|a| a.kind == "universal_fastmri_h5")
            .map(|a| a.spec.name),
    );
    for name in names {
        let lines = section(&real, name);
        assert!(
            lines.contains("(\"head.CoilCombineTransform.method\", True, \"text\"),"),
            "{name}: {lines}"
        );
        // Pinned (`mount`), mapped (`precision_mode`) and chain-mount-only (`sensitivity_key`,
        // `channel_groups`) options are not an arm's to give, so none is listed.
        for unlisted in [
            "mount",
            "precision_mode",
            "sensitivity_key",
            "channel_groups",
        ] {
            let option = format!("head.CoilCombineTransform.{unlisted}");
            assert!(!lines.contains(&option), "{name}: {lines}");
        }
    }
}
