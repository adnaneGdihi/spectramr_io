use super::super::error::Error;
use super::{Class, Refusal, samples};

/// `(variant, exception class, text)` of each sample, as the binding and the owners print them.
const EXPECTED: [(&str, &str, &str); 9] = [
    ("UnknownName", "ValueError", "\"x\" not in ['a', 'b']"),
    (
        "Option",
        "ValueError",
        "sigma must be a finite number > 0, got -1.0",
    ),
    ("Dtype", "TypeError", "abs is not served for bfloat16 maps"),
    (
        "NotPorted",
        "NotImplementedError",
        "plane Cine: an x is not ported yet (data/datasets/cine.py serves it); see the port \
         table in native/README.md.",
    ),
    (
        "NoScope",
        "RuntimeError",
        "Noise draws random parameters and no spectramr_io.draw_scope is active; the \
         plane never draws from an unseeded or global generator. Open draw_scope(sample, \
         pass_index=..., seed=...) around the call (the loader opens one per sample).",
    ),
    (
        "NoSeed",
        "RuntimeError",
        "Noise draws random parameters, the draw scope gives no seed and no SeedPlan is \
         installed: call spectramr_io.seed(n) (spectramr installs a plan per run)",
    ),
    (
        "NeedsPython",
        "TypeError",
        "RandomGhosting: its Python inputs were not given to the stage",
    ),
    (
        "Shape",
        "ValueError",
        "out has shape [2, 3], the result is [3, 2]",
    ),
    (
        "Replay",
        "ValueError",
        "injected draw Noise.sigma is given twice",
    ),
];

#[test]
fn every_refusal_prints_its_text_and_names_its_exception() {
    let all = samples();
    for (variant, class, text) in EXPECTED {
        let (_, r) = all.iter().find(|(v, _)| v == variant).expect(variant);
        assert_eq!(r.to_string(), text, "{variant}");
        assert_eq!(r.class().exception(), class, "{variant}");
    }
}

#[test]
fn every_variant_is_expected_and_every_owner_class_prints_its_text() {
    for (variant, r) in samples() {
        match variant.strip_prefix("Owner:") {
            Some(class) => {
                assert_eq!(r.class().exception(), class);
                assert_eq!(r.to_string(), "owner text");
            }
            None => assert!(EXPECTED.iter().any(|(v, _, _)| *v == variant), "{variant}"),
        }
    }
}

#[test]
fn a_refusal_becomes_the_error_of_its_class() {
    for (variant, r) in samples() {
        let (want, text) = (r.class(), r.to_string());
        let e = Error::from(r);
        assert_eq!(e.to_string(), text, "{variant}");
        let got = match e {
            Error::Io(_) => Class::Io,
            Error::Value(_) => Class::Value,
            Error::Index(_) => Class::Index,
            Error::Key(_) => Class::Key,
            Error::Type(_) => Class::Type,
            Error::Unsupported(_) => Class::NotImplemented,
            Error::Runtime(_) => Class::Runtime,
            Error::Overflow(_) => Class::Overflow,
            Error::Memory(_) => Class::Memory,
            Error::Skip(_) | Error::MklUnavailable(_) => panic!("a refusal is never a skip"),
        };
        assert_eq!(got, want, "{variant}");
    }
}

#[test]
fn the_port_table_sentence_has_three_spellings_and_one_tail() {
    let tail = "; see the port table in native/README.md.";
    let a = Refusal::not_served("Q", "the map", Some("why")).to_string();
    let b = Refusal::not_served("Q", "the map", None).to_string();
    assert_eq!(a, format!("plane Q: the map is not served (why){tail}"));
    assert_eq!(b, format!("plane Q: the map is not served{tail}"));
    assert_eq!(
        Refusal::unserved("Q", "free".into()).to_string(),
        format!("plane Q: free{tail}")
    );
}

#[test]
fn every_class_names_a_distinct_exception() {
    let mut names: Vec<_> = samples()
        .iter()
        .filter(|(v, _)| v.starts_with("Owner:"))
        .map(|(_, r)| r.class().exception())
        .collect();
    let n = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!((n, names.len()), (9, 9));
}
