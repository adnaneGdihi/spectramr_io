//! The `ismrmrd` source's recon is its heads, `NufftAdjointRecon` then `CoilCombineTransform`
//! (`rss_image`), built at index build. Planted: a double-precision plan is refused there, naming
//! the source, the stage and `precision 'double'`; the row without its heads refuses the per-arm
//! recon options instead of serving a recon.

use super::super::datasets::heads::NO_HEAD;
use super::super::datasets::sources::{SOURCES, Source, head, parse_with_heads};
use super::super::sample::subject::Meta;
use super::heads::{Heads, head_fault};

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

/// The options `plane_spec.ismrmrd_options` passes, at `precision`.
fn options(precision: &str) -> Vec<(String, Meta)> {
    let stage = |k: &str, v: Meta| (format!("head.NufftAdjointRecon.{k}"), v);
    vec![
        ("include".into(), Meta::List(Vec::new())),
        (
            "im_size".into(),
            Meta::List(vec![Meta::Int(8), Meta::Int(8)]),
        ),
        (
            "trajectory_scale".into(),
            Meta::Float(std::f64::consts::TAU),
        ),
        ("paired_trajectory".into(), Meta::Bool(false)),
        ("precision".into(), s(precision)),
        ("compute".into(), Meta::None),
        stage("density_compensation", s("iterative")),
    ]
}

#[test]
fn the_ismrmrd_row_mounts_the_adjoint_then_the_coil_rss() {
    let names: Vec<&str> = head("ismrmrd").unwrap().iter().map(|h| h.stage).collect();
    assert_eq!(names, ["NufftAdjointRecon", "CoilCombineTransform"]);
    // The stage's defaulted modes are pinned, so the row never relies on a default.
    let fixed: Vec<&str> = head("ismrmrd").unwrap()[0]
        .fixed
        .iter()
        .map(|(k, _)| *k)
        .collect();
    for pinned in [
        "kspace_layout",
        "trajectory",
        "trajectory_key",
        "size_key",
        "axes_key",
        "dcf_iterations",
    ] {
        assert!(fixed.contains(&pinned), "{pinned}");
    }
    let (_, given) = parse_with_heads("ismrmrd", &options("single")).unwrap();
    let heads = Heads::build("ismrmrd", &given).unwrap();
    assert!(!heads.is_empty());
    assert_eq!(head_fault(SOURCES), None);
}

#[test]
fn a_double_precision_plan_is_refused_at_index_build_naming_the_stage() {
    let (_, given) = parse_with_heads("ismrmrd", &options("double")).unwrap();
    let e = Heads::build("ismrmrd", &given).err().unwrap().to_string();
    assert!(
        e.contains("dataset \"ismrmrd\" head stage \"NufftAdjointRecon\"")
            && e.contains("precision 'double'"),
        "{e}"
    );
}

#[test]
fn without_its_heads_the_row_refuses_the_recon_options() {
    let row = SOURCES.iter().find(|r| r.name == "ismrmrd").unwrap();
    let bare = Source {
        head: NO_HEAD,
        ..*row
    };
    let e = super::super::datasets::heads::split("ismrmrd", bare.head, &options("single"))
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("has no head stage \"NufftAdjointRecon\""), "{e}");
}

#[test]
fn an_arm_cannot_give_a_pinned_recon_key() {
    let mut o = options("single");
    o.push(("head.NufftAdjointRecon.kspace_key".into(), s("image")));
    let e = parse_with_heads("ismrmrd", &o).err().unwrap().to_string();
    assert!(e.contains("pins option \"kspace_key\""), "{e}");
}

#[test]
fn the_trajectory_scale_is_the_sources_and_no_longer_a_head_option() {
    let mut o = options("single");
    o.push((
        "head.NufftAdjointRecon.trajectory_scale".into(),
        Meta::Float(1.0),
    ));
    assert!(parse_with_heads("ismrmrd", &o).is_err());
}
