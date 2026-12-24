use super::super::degrade::{Source, names};
use super::spec::{parse, plane_spec_check, validate};
use super::table::{Status, plane_table};
use std::collections::BTreeSet;

#[test]
fn the_table_has_every_degrade_row_and_no_duplicate_kind() {
    let table = plane_table();
    let mut seen = BTreeSet::new();
    for r in &table {
        assert!(
            seen.insert((r.area, r.kind.clone())),
            "{} {} twice",
            r.area,
            r.kind
        );
        if !r.status.serves() {
            assert!(r.reason.is_some(), "{}:{} has no reason", r.area, r.kind);
        }
    }
    let degrade: Vec<&str> = table
        .iter()
        .filter(|r| r.area == "degrade")
        .map(|r| r.kind.as_str())
        .collect();
    let mut want = Vec::new();
    for s in [Source::Registry, Source::Core, Source::Twin] {
        want.extend(names(s).into_iter().map(|n| format!("{}/{n}", s.label())));
    }
    assert_eq!(degrade, want);
    assert_eq!(degrade.len(), 92);
    let refused = table
        .iter()
        .filter(|r| r.area == "degrade" && r.status == Status::Refused)
        .count();
    assert_eq!(refused, 5);
}

/// A spec of the right shape whose every kind the table serves.
fn spec(rules: &str, stage: &str, version: &str) -> String {
    let chain = format!(
        r#"{{"coil":null,"config":{{}},"normalization":null,"owner_role":"train","stages":[{stage}]}}"#
    );
    format!(
        concat!(
            r#"{{"chain":{{"inference":{c},"test":{c},"train":{c},"validation":{c}}},"#,
            r#""collate":{{"by_role":{{}},"strategy":"image"}},"#,
            r#""datasets":[{{"declared":{{}},"kind":"universal_fastmri_h5","options":{{"compute":null,"head.CoilCombineTransform.method":"none","head.CoilCombineTransform.pairing":"slice_interleave","precision":"single"}},"roles":["train"],"route":"kspace"}}],"#,
            r#""loader":{{"declared":{{}},"plan":{{"prefetch_factor":2}}}},"#,
            r#""patches":{{"plan":{{"auto":{{}},"kspace_truncation":null,"loader_patch":[64,64],"pads_smaller_slices":false,"post_twin_crop":null,"slice_size":null,"slice_source":"x","source":"y"}}}},"#,
            r#""plane_spec":{v},"#,
            r#""precision":{{"chain_entry_cast":null,"complex":"c","complex_held_as":null,"compute_complex":"c","compute_real":"r","mode":"single","real":"r"}},"#,
            r#""rules":{r},"#,
            r#""seeds":{{"determinism":"off","formula":"f","master":42,"overrides":{{}},"rule_version":1,"split":1,"streams":{{}},"strict_admission":false}},"#,
            r#""writers":[]}}"#
        ),
        c = chain,
        v = version,
        r = rules,
    )
}

const RULES: &str = r#"{"kspace.zero_std":"add_eps","undersample.mask_seed":42}"#;
const STAGE: &str = r#"{"kind":"CoilDropout","options":{"min_coils":1,"probability":0.5},"placement":"p","slot":"s","stages":[]}"#;

fn refusal(text: &str) -> (String, String, Option<String>) {
    let r = plane_spec_check(text.as_bytes()).unwrap_err();
    (r.area, r.kind, r.option)
}

#[test]
fn every_writer_lists_its_options_and_only_output_formats_take_any() {
    use super::super::core::publish::{FORMATS, OUTPUT_FORMATS, OUTPUT_OPTIONS};
    let rows: Vec<_> = plane_table()
        .into_iter()
        .filter(|r| r.area == "writer")
        .collect();
    assert_eq!(
        rows.iter().map(|r| r.kind.as_str()).collect::<Vec<_>>(),
        FORMATS
    );
    assert!(OUTPUT_FORMATS.iter().all(|f| FORMATS.contains(f)));
    for r in &rows {
        let options = r
            .options
            .as_deref()
            .expect("a writer row lists its options");
        let want: &[&str] = if OUTPUT_FORMATS.contains(&r.kind.as_str()) {
            &OUTPUT_OPTIONS
        } else {
            &[]
        };
        assert_eq!(options, want, "writer {}", r.kind);
        assert!(
            r.required.is_empty(),
            "writer {} requires an option",
            r.kind
        );
    }
}

#[test]
fn a_declared_output_writer_passes_and_planted_writer_options_refuse() {
    let text = spec(RULES, STAGE, "1");
    let writer = |w: &str| text.replacen(r#""writers":[]"#, &format!(r#""writers":[{w}]"#), 1);
    let full = r#"{"filename_template":"{subject_id}_{name}","multi_channel":{},"temporal":{}}"#;
    for kind in ["h5", "nifti", "npy"] {
        let ok = writer(&format!(r#"{{"kind":"{kind}","options":{full}}}"#));
        assert!(
            plane_spec_check(ok.as_bytes()).is_ok(),
            "{kind} with every option"
        );
    }
    // One per shape: an unknown option beside the listed ones, a listed option misspelt, and a
    // listed option on an encoder-only format.
    let planted = [
        ("npy", r#"{"bogus":1,"filename_template":"x"}"#, "bogus"),
        ("h5", r#"{"temporals":{}}"#, "temporals"),
        ("png", r#"{"filename_template":"x"}"#, "filename_template"),
        ("npz", r#"{"multi_channel":{}}"#, "multi_channel"),
    ];
    for (kind, options, bad) in planted {
        let text = writer(&format!(r#"{{"kind":"{kind}","options":{options}}}"#));
        let want = ("writer".to_owned(), kind.to_owned(), Some(bad.to_owned()));
        assert_eq!(refusal(&text), want);
    }
}

#[test]
fn a_served_spec_passes_and_its_digest_is_blake2b_256() {
    let text = spec(RULES, STAGE, "1");
    let digest = plane_spec_check(text.as_bytes()).unwrap();
    let want = blake2b_simd::Params::new()
        .hash_length(32)
        .hash(text.as_bytes());
    assert_eq!(digest, want.to_hex().as_str());
}

#[test]
fn planted_violations_name_the_offender() {
    let s = |r: &str, st: &str, v: &str| refusal(&spec(r, st, v));
    let some = |x: &str| Some(x.to_owned());
    assert_eq!(
        s(RULES, STAGE, "2"),
        ("spec".into(), "version".into(), None)
    );
    assert_eq!(s(RULES, STAGE, "1.0").1, "version");
    assert_eq!(s(RULES, STAGE, "true").1, "version");
    let unknown_rule = r#"{"made.up":1}"#;
    assert_eq!(
        s(unknown_rule, STAGE, "1"),
        ("rule".into(), "made.up".into(), None)
    );
    let bad_value = r#"{"kspace.zero_std":"nope"}"#;
    assert_eq!(
        s(bad_value, STAGE, "1"),
        ("rule".into(), "kspace.zero_std".into(), some("nope"))
    );
    let seed = r#"{"undersample.mask_seed":7}"#;
    assert_eq!(s(seed, STAGE, "1").2, some("7"));
    let kind = r#"{"kind":"Made","options":{},"placement":"p","slot":"s","stages":[]}"#;
    assert_eq!(s(RULES, kind, "1"), ("stage".into(), "Made".into(), None));
    let nested = STAGE.replacen(r#""stages":[]"#, &format!(r#""stages":[{kind}]"#), 1);
    assert_eq!(
        s(RULES, &nested, "1"),
        ("stage".into(), "Made".into(), None)
    );
    let no_slot = STAGE.replacen(r#""slot":"s","#, "", 1);
    assert_eq!(s(RULES, &no_slot, "1").2, some("slot"));
    let opt =
        r#"{"kind":"CoilDropout","options":{"bogus":1},"placement":"p","slot":"s","stages":[]}"#;
    assert_eq!(
        s(RULES, opt, "1"),
        ("stage".into(), "CoilDropout".into(), some("bogus"))
    );
    let extra =
        r#"{"extra":1,"kind":"CoilDropout","options":{},"placement":"p","slot":"s","stages":[]}"#;
    assert_eq!(s(RULES, extra, "1").2, some("extra"));
}

#[test]
fn a_plan_naming_an_option_a_shell_derives_is_refused() {
    for (kind, derived) in [
        ("SlabToChannel", "flatten_when"),
        ("SlabToChannel", "_flatten_when"),
        ("HomomorphicBiasFieldDecomposition", "image_key"),
        ("SliceProfileTransform", "thickness_text"),
        ("MetaTaskUndersample", "task_input"),
    ] {
        let st = format!(
            r#"{{"kind":"{kind}","options":{{"{derived}":1}},"placement":"p","slot":"s","stages":[]}}"#
        );
        let want = (
            "stage".to_owned(),
            kind.to_owned(),
            Some(derived.to_owned()),
        );
        assert_eq!(refusal(&spec(RULES, &st, "1")), want);
    }
}

#[test]
fn extra_and_missing_top_level_keys_are_refused() {
    let text = spec(RULES, STAGE, "1");
    let extra = text.replacen(r#""writers":[]"#, r#""writers":[],"zzz":1"#, 1);
    assert_eq!(refusal(&extra), ("spec".into(), "zzz".into(), None));
    let missing = text.replacen(r#","writers":[]"#, "", 1);
    assert_eq!(refusal(&missing), ("spec".into(), "writers".into(), None));
}

#[test]
fn unlisted_areas_and_unlisted_options_refuse() {
    let text = spec(RULES, STAGE, "1");
    let writer = |w: &str| text.replacen(r#""writers":[]"#, &format!(r#""writers":[{w}]"#), 1);
    let nifti = writer(r#"{"kind":"nifti","options":{}}"#);
    assert!(plane_spec_check(nifti.as_bytes()).is_ok());
    let opt = writer(r#"{"kind":"nifti","options":{"filename_templat":"x"}}"#);
    let named = Some("filename_templat".into());
    assert_eq!(refusal(&opt), ("writer".into(), "nifti".into(), named));
    let tiff = writer(r#"{"kind":"tiff","options":{}}"#);
    assert_eq!(refusal(&tiff), ("writer".into(), "tiff".into(), None));
    let ds = text.replacen(r#""options":{"compute"#, r#""options":{"a":1,"compute"#, 1);
    assert_eq!(
        refusal(&ds),
        (
            "dataset".into(),
            "universal_fastmri_h5".into(),
            Some("a".into())
        )
    );
}

#[test]
fn a_dataset_missing_a_required_option_is_refused_by_name() {
    let text = spec(RULES, STAGE, "1");
    let ds = text.replacen(r#""compute":null,"#, "", 1);
    assert_eq!(
        refusal(&ds),
        (
            "dataset".into(),
            "universal_fastmri_h5".into(),
            Some("compute".into())
        )
    );
}

#[test]
fn an_option_a_member_requires_is_refused_before_any_file_opens() {
    let text = spec(RULES, STAGE, "1");
    let kind = |options: &str| {
        let at = text.find(r#""kind":"universal_fastmri_h5""#).unwrap();
        let end = at + text[at..].find(r#","roles""#).unwrap();
        let ds = format!(r#""kind":"volume","options":{{{options}}}"#);
        format!("{}{ds}{}", &text[..at], &text[end..])
    };
    let frames = r#""compute":null,"frame_axis":0,"layout":"frames","precision":"single","target_source":"self""#;
    let whole = kind(&format!(r#"{frames},"total_frames":4"#));
    assert!(plane_spec_check(whole.as_bytes()).is_ok());
    let named = |o: &str| ("dataset".into(), "volume".into(), Some(o.to_owned()));
    assert_eq!(refusal(&kind(frames)), named("total_frames"));
    let unknown = whole.replacen(r#""frames""#, r#""frame""#, 1);
    assert_eq!(refusal(&unknown), named("layout"));
    // Another member does not need it.
    let series = r#""compute":null,"layout":"series","precision":"single""#;
    assert!(plane_spec_check(kind(series).as_bytes()).is_ok());
}

#[test]
fn dataset_rows_list_the_options_each_family_declares() {
    let row = plane_table()
        .into_iter()
        .find(|r| r.area == "dataset" && r.kind == "universal_fastmri_h5")
        .unwrap();
    let options = row.options.unwrap();
    assert!(options.iter().any(|o| o == "coil_maps"));
    let required: Vec<&str> = row.required.iter().map(String::as_str).collect();
    assert_eq!(
        required,
        [
            "precision",
            "compute",
            "head.CoilCombineTransform.method",
            "head.CoilCombineTransform.pairing"
        ]
    );
}

#[test]
fn every_byte_flip_and_truncation_is_refused_or_changes_the_digest() {
    let text = spec(RULES, STAGE, "1");
    let digest = plane_spec_check(text.as_bytes()).unwrap();
    let bytes = text.as_bytes();
    for i in (0..bytes.len()).step_by(7) {
        let mut b = bytes.to_vec();
        b[i] ^= 0x01;
        if let Ok(d) = plane_spec_check(&b) {
            assert_ne!(d, digest, "flip at {i}");
        }
        assert!(plane_spec_check(&bytes[..i]).is_err());
    }
    let parsed = parse(bytes).unwrap();
    assert!(validate(&parsed, &plane_table()).is_ok());
}
