//! The combine stage reads its derived options, and a plan cannot name them.

use super::super::super::sample::args::Args;
use super::super::super::sample::subject::Meta;
use super::super::stage::StageSpec;
use super::super::stage_kinds::row;
use super::combine::{CoilCombine, Method};

fn given(extra: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut v: Vec<(String, Meta)> = vec![
        ("method".into(), Meta::Str("rss_image".into())),
        ("keys".into(), Meta::List(vec![Meta::Str("input".into())])),
        ("sensitivity_key".into(), Meta::Str("s".into())),
        ("channel_groups".into(), Meta::Int(2)),
        ("real_input".into(), Meta::Str("refuse".into())),
        ("pairing".into(), Meta::Str("slice_interleave".into())),
    ];
    for (k, x) in extra {
        v.retain(|(n, _)| n != k);
        v.push(((*k).into(), x.clone()));
    }
    v
}

fn build(extra: &[(&str, Meta)]) -> Result<CoilCombine, String> {
    let g = given(extra);
    let a = Args::new(&CoilCombine::SPEC, &g).map_err(|r| r.to_string())?;
    CoilCombine::build(&a).map_err(|r| r.to_string())
}

#[test]
fn the_derived_options_are_read_and_a_bad_value_is_refused_by_name() {
    let c = build(&[]).unwrap();
    assert!(matches!(c.method, Method::RssImage) && c.groups == 2);
    assert_eq!(
        build(&[("method", Meta::Str("x".into()))]).err().unwrap(),
        "Unknown method: x"
    );
    let e = build(&[("real_input", Meta::Str("x".into()))])
        .err()
        .unwrap();
    assert!(e.starts_with("_real_input \"x\" is not one of"), "{e}");
    assert!(build(&[("pairing", Meta::Str("x".into()))]).is_err());
    assert!(build(&[("channel_groups", Meta::Int(-1))]).is_err());
}

#[test]
fn a_plan_that_names_a_derived_option_is_refused_as_unknown() {
    let r = row("CoilCombineTransform").unwrap();
    let listed = r.spec.unwrap().names();
    assert_eq!(
        listed,
        ["method", "keys", "sensitivity_key", "channel_groups"]
    );
    for name in ["pairing", "real_input"] {
        let g = vec![(name.to_owned(), Meta::Str("x".into()))];
        let e = Args::new(r.spec.unwrap(), &g).unwrap_err().to_string();
        assert!(e.contains(&format!("{name:?}")), "{e}");
    }
}
