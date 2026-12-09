//! The two normalisations build from their shells' options and refuse an unknown strategy, a
//! plane rule outside its table (naming the shell attribute), a malformed range and an unknown
//! scale domain with the texts the attribute reads raised.

use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::row;

pub(super) fn build(kind: &str, given: Vec<(&str, Meta)>) -> Result<(), String> {
    let b = row(kind)
        .and_then(|r| r.build.as_ref())
        .expect("a built row");
    let given: Vec<_> = given.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let args = Args::new(b.spec, &given).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
}

pub(super) fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn image(strategy: &str, out_range: Meta, zero_std: &str) -> Result<(), String> {
    build(
        "ImageNormalizationTransform",
        vec![
            ("strategy", s(strategy)),
            ("eps", Meta::Float(1e-8)),
            ("out_range", out_range),
            ("percentile", Meta::Float(99.5)),
            ("clamp", Meta::Bool(true)),
            ("min_scale", Meta::Int(0)),
            ("source", s("input")),
            ("zero_std", s(zero_std)),
            (
                "magnitude",
                s(super::super::normalize::Magnitude::NAMES[0].0),
            ),
        ],
    )
}

fn range() -> Meta {
    Meta::Tuple(vec![Meta::Float(0.0), Meta::Int(1)])
}

#[test]
fn image_normalization_builds_every_strategy_and_reads_every_option() {
    for strategy in ["none", "percentile", "zscore", "minmax"] {
        let zero_std = super::super::normalize::ZeroStd::NAMES[0].0;
        let magnitude = super::super::normalize::Magnitude::NAMES[0].0;
        let r = build(
            "ImageNormalizationTransform",
            vec![
                ("strategy", s(strategy)),
                ("eps", Meta::Float(1e-8)),
                ("out_range", range()),
                ("percentile", Meta::None),
                ("clamp", Meta::None),
                ("min_scale", Meta::None),
                ("source", s("input")),
                ("zero_std", s(zero_std)),
                ("magnitude", s(magnitude)),
            ],
        );
        assert_eq!(r.is_ok(), strategy != "percentile", "{strategy}: {r:?}");
    }
}

#[test]
fn an_unknown_strategy_rule_or_range_is_refused_with_the_owner_text() {
    let zero_std = super::super::normalize::ZeroStd::NAMES[0].0;
    let text = image("robust", range(), zero_std).unwrap_err();
    assert_eq!(text, "Unknown normalization strategy: robust");
    let text = image("zscore", range(), "drop").unwrap_err();
    assert!(
        text.starts_with("_zero_std \"drop\" is not one of ["),
        "{text}"
    );
    for bad in [Meta::Tuple(vec![Meta::Float(0.0)]), s("0,1")] {
        let text = image("minmax", bad, zero_std).unwrap_err();
        assert!(text.contains("out_range"), "{text}");
    }
}

fn kspace(domain: &str, pe: Meta, patch: &str, center: Meta) -> Result<(), String> {
    build(
        "KSpaceNormalizationTransform",
        vec![
            ("percentile", Meta::Float(99.0)),
            ("eps", Meta::Float(1e-8)),
            ("log_scaling", Meta::Bool(false)),
            ("center_fraction", center),
            ("scale_domain", s(domain)),
            ("phase_encode_axis", pe),
            ("scale_reference", s("input")),
            ("patch_dims", s(patch)),
        ],
    )
}

#[test]
fn kspace_normalization_builds_and_refuses_an_unknown_domain_or_patch_rule() {
    let patch = super::super::kspace_scale::PatchDims::NAMES[0].0;
    kspace("kspace", Meta::None, patch, Meta::None).unwrap();
    kspace("kspace", Meta::Int(1), patch, Meta::Float(0.08)).unwrap();
    let text = kspace("frequency", Meta::None, patch, Meta::None).unwrap_err();
    let want = super::super::kspace_scale::Domain::parse("frequency", None)
        .err()
        .map(|e| e.to_string());
    assert_eq!(Some(text), want);
    let text = kspace("kspace", Meta::None, "volume", Meta::None).unwrap_err();
    assert!(
        text.starts_with("_patch_dims \"volume\" is not one of ["),
        "{text}"
    );
    let text = kspace("kspace", Meta::Str("1".into()), patch, Meta::None).unwrap_err();
    assert!(text.contains("phase_encode_axis"), "{text}");
}
