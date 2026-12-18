//! The token of every draw shape of the scope, as literals: a byte changed in a token is a changed
//! seed for every sample of every run, so each shape is pinned here against an independent spelling.

use super::id::{DrawId, Piece, Rendered};
use super::scope::{DrawKey, DrawScope};
use super::seed::{Item, derive_seed};

const ROOTS: [&str; 4] = ["0", "7", "-3", "18446744073709551616"];

fn scope(root: &str, pass: i64, sample: &str) -> DrawScope {
    let key = DrawKey {
        root: root.into(),
        pass,
        sample: sample.into(),
    };
    DrawScope::new(Ok(key), 0)
}

fn want(root: &str, token: &str) -> u64 {
    derive_seed(Item::Dec(root), "data_sample", &[Item::Str(token)]).unwrap()
}

#[test]
fn a_scope_draw_is_keyed_pass_sample_operation_counter() {
    for root in ROOTS {
        let mut s = scope(root, 3, "s9");
        assert_eq!(s.seed("op").unwrap(), want(root, "plane|3|s9|op|0"));
        assert_eq!(s.seed("op").unwrap(), want(root, "plane|3|s9|op|1"));
        assert_eq!(s.draws, 2);
        let at = s.seed_of("op", "s2").unwrap();
        assert_eq!(at, want(root, "plane|3|s9|op|s2"));
        assert_eq!(s.draws, 2);
        let edge = scope(root, -1, "").seed("Queue.shuffle_patches").unwrap();
        assert_eq!(edge, want(root, "plane|-1||Queue.shuffle_patches|0"));
    }
}

#[test]
fn a_scope_stream_is_the_stream_of_its_seed() {
    let (mut a, mut b) = (scope("7", 1, "x"), scope("7", 1, "x"));
    assert_eq!(a.stream("op").unwrap().seed(), b.seed("op").unwrap());
}

#[test]
fn a_run_draw_is_keyed_by_the_root_alone() {
    for root in ROOTS {
        let token = "plane|run|synthetic|5";
        for (pass, sample) in [(0, "a"), (9, "b")] {
            let got = scope(root, pass, sample)
                .run_stream("synthetic", "5")
                .unwrap();
            assert_eq!(got.seed(), want(root, token));
        }
        let token = "plane|run|RandomMotionBlur|direction|2";
        for (pass, sample) in [(0, "a"), (9, "b")] {
            let dir =
                scope(root, pass, sample).instance_stream("RandomMotionBlur", "direction", "2");
            assert_eq!(dir.unwrap().seed(), want(root, token));
        }
        // The instance key is the run tag it replaced, byte for byte.
        let tag = scope(root, 0, "a").run_stream("RandomMotionBlur", "direction|2");
        assert_eq!(tag.unwrap().seed(), want(root, token));
    }
}

#[test]
fn a_scope_draw_without_a_subject_is_keyed_s_n_and_leaves_the_counter() {
    for root in ROOTS {
        let s = scope(root, 4, "queue.shuffle");
        let got = s.scope_stream_at("Queue.shuffle_patches", 0).unwrap();
        let token = "plane|4|queue.shuffle|Queue.shuffle_patches|s0";
        assert_eq!(got.seed(), want(root, token));
        assert_eq!(s.draws, 0);
    }
}

#[test]
fn every_draw_id_renders_its_pinned_key() {
    let s = |t: &str| Piece::Str(t.into());
    let data = "data_sample";
    let cases = [
        (
            DrawId::PerDraw {
                pass: 3,
                sample: "s9",
                op: "op",
                k: "0",
            },
            data,
            vec![s("plane|3|s9|op|0")],
        ),
        (
            DrawId::PerRun { op: "o", tag: "t" },
            data,
            vec![s("plane|run|o|t")],
        ),
        (
            DrawId::PerInstance {
                op: "o",
                tag: "t",
                instance: "i",
            },
            data,
            vec![s("plane|run|o|t|i")],
        ),
        (
            DrawId::PerSample {
                op: "op",
                file_id: "f",
                slice: "3",
                salt: "None",
            },
            data,
            vec![s("op|f|3|None")],
        ),
        (
            DrawId::Role { role: "train" },
            data,
            vec![s("plane|role|train")],
        ),
        (
            DrawId::RepMask {
                file_id: "f",
                slice: -1,
                tag: "m1",
            },
            "complementary_rep_masking",
            vec![s("f"), Piece::Int(-1), s("m1")],
        ),
        (
            DrawId::Axis {
                scope: "twin_native/noise",
            },
            "degradation_axis",
            vec![s("twin_native/noise")],
        ),
        (
            DrawId::TwinStage { stage: "b1" },
            "twin_stage",
            vec![s("b1")],
        ),
        (
            DrawId::PdeNoise { family: "darcy" },
            "pde_synthetic",
            vec![s("darcy")],
        ),
        (
            DrawId::PdeSample {
                problem: "burgers_1d",
                split: "val",
                idx: 3,
            },
            "data_sample",
            vec![s("pde_synthetic|burgers_1d|val|3")],
        ),
        (DrawId::Lesion, "synthetic_lesion", vec![]),
        (DrawId::Marker, "synthetic_marker", vec![]),
    ];
    for (id, name, items) in cases {
        assert_eq!(id.render(), Rendered { name, items }, "{id:?}");
    }
}

#[test]
fn a_token_that_differs_by_one_byte_is_another_seed() {
    let base = want("7", "plane|3|s9|op|0");
    for other in [
        "plane|3|s9|op|1",
        "plane|3|s9|oP|0",
        "plane|3|s8|op|0",
        "plane|4|s9|op|0",
    ] {
        assert_ne!(base, want("7", other), "{other}");
    }
}
