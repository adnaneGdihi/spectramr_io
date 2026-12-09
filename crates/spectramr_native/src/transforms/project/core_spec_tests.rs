//! The core-handle rows read their handle as a resource, refuse a handle of another type by
//! option name, and refuse an unlisted option.

use super::super::super::super::sample::args::{Args, Res};
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::row;
use std::sync::Arc;

fn espirit(cache: Option<Res>, extra: Option<(&str, Meta)>) -> Result<(), String> {
    let b = row("ESPIRiTSensitivityTransform")
        .and_then(|r| r.build.as_ref())
        .expect("built");
    let mut given = vec![
        ("acs_size".to_owned(), Meta::Int(24)),
        ("kernel_size".to_owned(), Meta::Int(6)),
        ("eigen_threshold".to_owned(), Meta::Float(0.02)),
        (
            "keys".to_owned(),
            Meta::Tuple(vec![Meta::Str("kspace".into())]),
        ),
        ("strict".to_owned(), Meta::Bool(false)),
    ];
    given.extend(extra.map(|(k, v)| (k.to_owned(), v)));
    let res: Vec<_> = cache.map(|c| ("cache".to_owned(), c)).into_iter().collect();
    let args = Args::with_resources(b.spec, &given, &res).map_err(|r| r.to_string())?;
    (b.make)(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())
}

#[test]
fn espirit_builds_without_a_cache_and_refuses_a_handle_of_another_type() {
    assert!(espirit(None, None).is_ok());
    let wrong = espirit(Some(Res::Core(Arc::new(3_u8))), None).unwrap_err();
    assert!(
        wrong.contains("cache") && wrong.contains("MapCache"),
        "{wrong}"
    );
}

#[test]
fn an_option_the_row_does_not_list_is_refused() {
    let text = espirit(None, Some(("cache_max_mb", Meta::Float(1.0)))).unwrap_err();
    assert!(text.contains("cache_max_mb"), "{text}");
}

#[test]
fn the_mrf_row_needs_its_windows_handle_and_refuses_the_wrong_type() {
    let b = row("MRFSpiralTrajectorySimulation")
        .and_then(|r| r.build.as_ref())
        .expect("built");
    assert!(
        Args::with_resources(b.spec, &[], &[]).is_err(),
        "windows is required"
    );
    let res = vec![("windows".to_owned(), Res::Core(Arc::new(3_u8)))];
    let args = Args::with_resources(b.spec, &[], &res).unwrap();
    let wrong = (b.make)(&args).err().expect("a refusal").to_string();
    assert!(
        wrong.contains("windows") && wrong.contains("SpiralWindows"),
        "{wrong}"
    );
}
