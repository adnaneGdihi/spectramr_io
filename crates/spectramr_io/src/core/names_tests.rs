use super::super::refusal::Refusal;
use super::{List, Names, named};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    A,
    B,
}

const PAIRS: Names<Kind> = Names::pairs(
    &[("a", Kind::A), ("b", Kind::B)],
    "kind {name:?}; one of {legal}",
    List::Plain,
);
const PARALLEL: Names<Kind> = Names::parallel(
    &["a", "b"],
    &[Kind::A, Kind::B],
    "kind {name}; one of {legal}",
    List::Parens,
);

#[test]
fn a_known_name_is_its_value() {
    assert_eq!(PAIRS.parse("b"), Ok(Kind::B));
    assert_eq!(PARALLEL.parse("a"), Ok(Kind::A));
    assert_eq!(named(&[("a", 1), ("b", 2)], "b"), Some(2));
}

#[test]
fn an_unknown_name_raises_unknown_name_listing_the_legal_names() {
    for names in [PAIRS, PARALLEL] {
        match names.parse("zz") {
            Err(Refusal::UnknownName { name, legal, .. }) => {
                assert_eq!(name, "zz");
                assert_eq!(legal, ["a", "b"]);
            }
            other => panic!("not an UnknownName: {other:?}"),
        }
    }
    assert_eq!(
        PAIRS.parse("zz").unwrap_err().to_string(),
        "kind \"zz\"; one of a, b"
    );
    assert_eq!(
        PARALLEL.parse("zz").unwrap_err().to_string(),
        "kind zz; one of ('a', 'b')"
    );
}

#[test]
fn the_list_spellings_differ_per_owner() {
    let l = ["x", "y"];
    assert_eq!(List::Brackets.render(&l), "['x', 'y']");
    assert_eq!(List::Parens.render(&l), "('x', 'y')");
    assert_eq!(List::Plain.render(&l), "x, y");
}

#[test]
fn a_name_that_looks_like_a_placeholder_is_printed_not_expanded() {
    let e = Refusal::unknown("{name} then {legal}", "{legal}", &["a"], List::Plain);
    assert_eq!(e.to_string(), "{legal} then a");
}
