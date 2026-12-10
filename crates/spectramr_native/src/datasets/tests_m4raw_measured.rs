//! The split target modes (`r2r`, `nullspace_r2r`) serve the measured input repetition unsplit:
//! the Noise2Noise strategy splits it. Under the repetition stack the stack is the input alone and
//! no target is served; without the stack the mode is refused.

use super::super::core::error::Error;
use super::super::core::error::Result;
use super::super::sample::Meta;
use super::family::{Family, Key, Missing, spec};
use super::m4raw::M4Raw;
use super::options::Options;
use super::tests_m4raw_memo::{entries, files};
use std::path::Path;

const EXTRAS: [&str; 3] = [
    "emit_alternate_input",
    "emit_heldout_repetitions",
    "emit_target_alt",
];

fn family(target_mode: &str, stack: bool) -> Result<M4Raw> {
    family_with(target_mode, stack, "")
}

/// `on` names the one extra (of `EXTRAS`) set true; "" sets none.
fn family_with(target_mode: &str, stack: bool, on: &str) -> Result<M4Raw> {
    let s = |v: &str| Meta::Str(v.into());
    let all: Vec<(String, Meta)> = [
        ("group", s("repetitions")),
        ("use_repetitions", Meta::Bool(true)),
        ("target_mode", s(target_mode)),
        ("nex_target_exclude_input", Meta::Bool(false)),
        ("nex_fallback", s("error")),
        ("coil_processing_mode", s("none")),
        (EXTRAS[0], Meta::Bool(on == EXTRAS[0])),
        (EXTRAS[1], Meta::Bool(on == EXTRAS[1])),
        (EXTRAS[2], Meta::Bool(on == EXTRAS[2])),
        ("repetition_stack", Meta::Bool(stack)),
        ("precision", s("single")),
        ("compute", Meta::None),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    let o = Options::new(spec("m4raw_repetition")?, &all)?;
    let f = M4Raw::parse(&o)?;
    o.text("group")?;
    o.finish()?;
    Ok(f)
}

#[test]
fn a_split_target_without_the_stack_is_refused() {
    for mode in ["r2r", "nullspace_r2r"] {
        match family(mode, false) {
            Err(Error::Value(m)) => assert!(
                m.contains("split by the Noise2Noise strategy")
                    && m.contains("n2n_pairing 'ordered'"),
                "{mode}: {m}"
            ),
            Err(e) => panic!("{mode}: refused with the wrong error: {e:?}"),
            Ok(_) => panic!("{mode} without the repetition stack was accepted"),
        }
    }
    // The refusal is the split's alone: a non-split mode without the stack still parses.
    assert!(family("complex_mean", false).is_ok());
}

/// PLANTED: under a split each extra would align the one served repetition onto itself.
#[test]
fn a_split_target_refuses_every_extra_repetition_by_name() {
    for mode in ["r2r", "nullspace_r2r"] {
        for name in EXTRAS {
            match family_with(mode, true, name) {
                Err(Error::Value(m)) => assert!(m.contains(&format!("refuses {name}")), "{m}"),
                Err(e) => panic!("{mode} {name}: refused with the wrong error: {e:?}"),
                Ok(_) => panic!("{mode} accepted {name}"),
            }
        }
    }
    // The refusal is the split's alone.
    assert!(family_with("complex_mean", false, EXTRAS[0]).is_ok());
}

#[test]
fn a_split_target_serves_the_measured_input_as_the_stack_alone() {
    let paths = files("measured");
    let es = entries(&paths, &[Some(2), None]);
    let key: Key = Err(Missing::Scope);
    for mode in ["r2r", "nullspace_r2r"] {
        let f = family(mode, true).unwrap();
        for (i, e) in es.iter().enumerate() {
            let item = f.item(i, e, &key).unwrap();
            let keys: Vec<&str> = item.subject.keys().collect();
            for gone in ["target", "kspace", "input_measured"] {
                assert!(
                    !keys.contains(&gone),
                    "{mode} item {i} serves {gone}: {keys:?}"
                );
            }
            let input = item.subject.image("input").unwrap();
            let stack = item.subject.image("kspace_reps").unwrap();
            assert_eq!(
                stack.shape(),
                input.shape(),
                "{mode} item {i}: one stack slot"
            );
            assert_eq!(
                stack.data().bytes(),
                input.data().bytes(),
                "{mode} item {i}"
            );
        }
    }
    // The input is the acquired repetition 0, unsplit: as `same_repetition` serves it.
    let plain = family("same_repetition", false).unwrap();
    let split = family("r2r", true).unwrap();
    for (i, e) in es.iter().enumerate() {
        let a = plain.item(i, e, &key).unwrap();
        let b = split.item(i, e, &key).unwrap();
        let (a, b) = (
            a.subject.image("input").unwrap(),
            b.subject.image("input").unwrap(),
        );
        assert_eq!(a.data().bytes(), b.data().bytes(), "item {i}");
    }
    std::fs::remove_dir_all(Path::new(&paths[0]).parent().unwrap()).unwrap();
}
