//! The combine stage reads its derived options at each mount, refuses a mount's option given to
//! the other mount, and a plan cannot name the derived options.

use super::super::super::sample::args::Args;
use super::super::super::sample::precision::Mode;
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::super::stage_kinds::row;
use super::coil_head::{HeadMode, Served};
use super::combine::Method;
use super::combine_spec::CoilStage;

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn chain_given() -> Vec<(&'static str, Meta)> {
    vec![
        ("method", s("rss_image")),
        ("keys", Meta::List(vec![s("input")])),
        ("sensitivity_key", s("s")),
        ("channel_groups", Meta::Int(2)),
        ("real_input", s("refuse")),
        ("pairing", s("slice_interleave")),
        ("mount", s("chain")),
        ("precision", s("single")),
    ]
}

fn head_given() -> Vec<(&'static str, Meta)> {
    vec![
        ("method", s("rss")),
        ("keys", Meta::List(vec![s("kspace"), s("image")])),
        ("served", s("by_image_key")),
        ("image_key", s("image")),
        ("real_input", s("odd_channels_are_magnitudes")),
        ("pairing", s("zero_imag")),
        ("mount", s("head")),
        ("precision", s("plan")),
        ("precision_mode", s("double")),
        ("compute", Meta::None),
    ]
}

/// The stage from `base` with `extra` replacing or adding values, `Args::finish` included.
fn build(base: Vec<(&'static str, Meta)>, extra: &[(&str, Meta)]) -> Result<CoilStage, String> {
    let mut v: Vec<(String, Meta)> = base.into_iter().map(|(k, m)| (k.into(), m)).collect();
    for (k, x) in extra {
        v.retain(|(n, _)| n != k);
        v.push(((*k).into(), x.clone()));
    }
    let a = Args::new(&CoilStage::SPEC, &v).map_err(|r| r.to_string())?;
    let built = CoilStage::build(&a).map_err(|r| r.to_string())?;
    a.finish().map_err(|r| r.to_string())?;
    Ok(built)
}

#[test]
fn the_derived_options_are_read_and_a_bad_value_is_refused_by_name() {
    let Ok(CoilStage::Chain(c)) = build(chain_given(), &[]) else {
        panic!("the chain mount builds the mid-chain combine");
    };
    assert!(matches!(c.method, Method::RssImage) && c.groups == 2);
    let chain = |extra: &[(&str, Meta)]| build(chain_given(), extra);
    assert_eq!(
        chain(&[("method", s("x"))]).err().unwrap(),
        "Unknown method: x"
    );
    let e = chain(&[("real_input", s("x"))]).err().unwrap();
    assert!(e.starts_with("_real_input \"x\" is not one of"), "{e}");
    assert!(chain(&[("pairing", s("x"))]).is_err());
    assert!(chain(&[("channel_groups", Meta::Int(-1))]).is_err());
}

#[test]
fn the_head_mount_reads_the_mode_the_axes_and_the_precision_plan() {
    let Ok(CoilStage::Head(h)) = build(head_given(), &[]) else {
        panic!("the head mount builds the dataset's coil processing");
    };
    assert!(matches!(h.mode, HeadMode::Rss(_)));
    assert_eq!((h.plan.mode, h.keys.len()), (Mode::Double, 2));
    let axes = [
        ("method", s("composable")),
        ("combine", s("none")),
        ("domain", s("kspace")),
        ("channels", s("magnitude")),
    ];
    let Ok(CoilStage::Head(h)) = build(head_given(), &axes) else {
        panic!("a per-coil magnitude with combine none is a head mount");
    };
    assert!(matches!(h.mode, HeadMode::Axes(_)));
    // The triple the fastMRI family read before M4 (`fastmri_composable_reads_its_three_plan_axes`).
    let sense = [
        axes[0].clone(),
        ("combine", s("sense")),
        axes[2].clone(),
        axes[3].clone(),
    ];
    let Ok(CoilStage::Head(h)) = build(head_given(), &sense) else {
        panic!("composable fastMRI refused its plan axes at the head mount");
    };
    assert!(matches!(h.mode, HeadMode::Axes(_)));
    let e = build(head_given(), &[("method", s("sum"))]).err().unwrap();
    assert!(e.contains("Unknown coil_processing_mode: sum"), "{e}");
}

/// Planted violations, one per rule the two mounts add: each turns the build red.
#[test]
fn each_mount_refuses_the_other_mounts_rules() {
    type Case = (
        Vec<(&'static str, Meta)>,
        (&'static str, Meta),
        &'static str,
    );
    let cases: [Case; 9] = [
        (
            chain_given(),
            ("precision", s("plan")),
            "reads precision 'single'",
        ),
        (
            head_given(),
            ("precision", s("single")),
            "reads precision 'plan'",
        ),
        (
            head_given(),
            ("real_input", s("refuse")),
            "the head mount reads",
        ),
        (
            chain_given(),
            ("real_input", s("odd_channels_are_magnitudes")),
            "is not one of",
        ),
        (
            chain_given(),
            ("mount", s("tail")),
            "one of 'chain', 'head'",
        ),
        (
            chain_given(),
            ("precision_mode", s("single")),
            "was given and not read",
        ),
        (
            head_given(),
            ("channel_groups", Meta::Int(1)),
            "was given and not read",
        ),
        (
            chain_given(),
            ("served", s("kspace")),
            "was given and not read",
        ),
        (
            head_given(),
            ("served", s("by_dtype")),
            "served \"by_dtype\": one of [\"kspace\", \"image\", \"by_image_key\"]",
        ),
    ];
    for (base, (k, v), want) in cases {
        let e = build(base, &[(k, v)]).err().unwrap_or_default();
        assert!(e.contains(want), "{k}: {e}");
    }
}

/// The head's domain is declared, never inferred: `served` is required at the head mount, and
/// `kspace` refuses an `image_key` it would not read.
#[test]
fn the_head_reads_its_declared_domain_and_refuses_an_image_key_it_does_not_read() {
    let Ok(CoilStage::Head(h)) = build(head_given(), &[]) else {
        panic!("by_image_key builds");
    };
    assert_eq!(h.served, Served::ByImageKey("image".into()));
    let mut kspace = head_given();
    kspace.retain(|(k, _)| *k != "image_key");
    for (name, want) in [("kspace", Served::KSpace), ("image", Served::Image)] {
        let e = build(head_given(), &[("served", s(name))])
            .err()
            .unwrap_or_default();
        assert!(
            e.contains(&format!("served '{name}' reads no image_key")),
            "{e}"
        );
        let Ok(CoilStage::Head(h)) = build(kspace.clone(), &[("served", s(name))]) else {
            panic!("{name} without image_key builds");
        };
        assert_eq!(h.served, want);
    }
    kspace.retain(|(k, _)| *k != "served");
    let e = build(kspace, &[]).err().unwrap_or_default();
    assert!(e.contains("served is required and was not given"), "{e}");
    let mut no_key = head_given();
    no_key.retain(|(k, _)| *k != "image_key");
    let e = build(no_key, &[]).err().unwrap_or_default();
    assert!(e.contains("image_key is required and was not given"), "{e}");
}

#[test]
fn a_plan_that_names_a_derived_option_is_refused_as_unknown() {
    let r = row("CoilCombineTransform").unwrap();
    let listed = r.spec.unwrap().names();
    assert_eq!(
        listed,
        ["method", "keys", "sensitivity_key", "channel_groups"]
    );
    for name in ["pairing", "real_input", "mount", "precision", "served"] {
        let g = vec![(name.to_owned(), s("x"))];
        let e = Args::new(r.spec.unwrap(), &g).unwrap_err().to_string();
        assert!(e.contains(&format!("{name:?}")), "{e}");
    }
}

/// `reference` belongs to `phase_reference_rss` at the head: planted, one per rule.
#[test]
fn phase_reference_rss_reads_its_reference_and_no_other_method_does() {
    let pr = [
        ("method", s("phase_reference_rss")),
        ("reference", s("input")),
    ];
    let Ok(CoilStage::Head(h)) = build(head_given(), &pr) else {
        panic!("phase_reference_rss with a reference builds at the head");
    };
    assert_eq!(h.mode, HeadMode::PhaseReferenceRss);
    let p = h.phase_ref.as_ref().unwrap();
    assert_eq!(p.reference, "input");
    assert_eq!((p.split_key.as_deref(), p.pe_last), (None, None));
    let cases: [(Vec<(&str, Meta)>, &str); 3] = [
        (vec![("method", s("phase_reference_rss"))], "none is given"),
        (
            vec![("reference", s("input"))],
            "read by method 'phase_reference_rss' only",
        ),
        (
            vec![("reference", Meta::Int(0)), pr[0].clone()],
            "reference",
        ),
    ];
    for (extra, want) in cases {
        let e = build(head_given(), &extra).err().unwrap_or_default();
        assert!(e.contains(want), "{extra:?}: {e}");
    }
    let e = build(chain_given(), &[("reference", s("input"))])
        .err()
        .unwrap_or_default();
    assert!(e.contains("was given and not read"), "{e}");
}

/// The cross-contrast and support options are read under `phase_reference_rss` only, and a bad
/// phase-encode axis is refused: planted, one per rule.
#[test]
fn the_phase_reference_options_are_read_by_that_method_only() {
    let full = [
        ("method", s("phase_reference_rss")),
        ("reference", s("input")),
        ("split_key", s("_coil_split")),
        ("self_referenced", Meta::List(vec![s("kspace_source")])),
        ("phase_encode_axis", Meta::Int(-2)),
    ];
    let Ok(CoilStage::Head(h)) = build(head_given(), &full) else {
        panic!("phase_reference_rss with its options builds at the head");
    };
    let p = h.phase_ref.unwrap();
    assert_eq!(p.split_key.as_deref(), Some("_coil_split"));
    assert_eq!(p.self_referenced, ["kspace_source"]);
    assert_eq!(p.pe_last, Some(false));
    for extra in &full[2..] {
        let e = build(head_given(), std::slice::from_ref(extra))
            .err()
            .unwrap_or_default();
        assert!(e.contains("was given and not read"), "{extra:?}: {e}");
    }
    let bad = [
        full[0].clone(),
        full[1].clone(),
        ("phase_encode_axis", Meta::Int(0)),
    ];
    let e = build(head_given(), &bad).err().unwrap_or_default();
    assert!(e.contains("phase_encode_axis"), "{e}");
}
