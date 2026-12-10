//! `Heads::apply`'s key order and private keys (M8d-3 Corrections 1 and 2), each with a planted
//! violation: a key the source reserved keeps its slot, a key it did not joins the end, a private
//! key no stage consumed raises instead of being dropped, and a private key the source serves on
//! purpose (in its order) passes. A source without heads gets the private-key check too.

use super::super::core::error::Result;
use super::super::datasets::item::Item;
use super::super::sample::array::Array;
use super::super::sample::subject::{Entry, Meta, Subject};
use super::super::sample::{Domain, Image, Kind};
use super::super::transforms::stage::{Missing, Stage, StageCtx};
use super::heads::Heads;

/// Adds each of its keys as an int stamp.
struct Adds(Vec<&'static str>);

impl Stage for Adds {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        for k in &self.0 {
            s.insert((*k).to_owned(), Entry::Meta(Meta::Int(1)));
        }
        Ok(())
    }
}

fn item(order: &[&str], private: &[&str]) -> Item {
    let a = Array::owned(&[1, 2, 2, 1], vec![0.0f32; 4]).unwrap();
    let image = Image::new(a, None, Kind::Scalar, Domain::Image).unwrap();
    let mut slots = vec![("input".to_owned(), Entry::Image(image))];
    slots.extend(
        private
            .iter()
            .map(|k| ((*k).to_owned(), Entry::Meta(Meta::Int(0)))),
    );
    Item {
        subject: Subject::new(slots).unwrap(),
        links: Vec::new(),
        order: order.iter().map(|k| (*k).to_owned()).collect(),
        plain: Vec::new(),
        notes: Vec::new(),
    }
}

fn applied(stages: Vec<&'static str>, mut it: Item) -> std::result::Result<Item, String> {
    let heads = Heads::of(vec![Box::new(Adds(stages))]);
    heads
        .apply(&mut it, &Err(Missing::Scope))
        .map_err(|e| e.to_string())?;
    Ok(it)
}

#[test]
fn a_reserved_key_keeps_its_slot_and_an_unreserved_one_joins_the_end() {
    let it = applied(
        vec!["late", "target"],
        item(&["input", "target", "slice_index"], &[]),
    )
    .unwrap();
    assert_eq!(it.order, ["input", "target", "slice_index", "late"]);
}

#[test]
fn a_private_key_no_stage_consumed_raises() {
    let err = applied(vec!["_forgotten"], item(&["input"], &[])).unwrap_err();
    assert!(err.contains("private key \"_forgotten\" is left"), "{err}");
    let err = applied(vec![], item(&["input"], &["_served_unconsumed"])).unwrap_err();
    assert!(err.contains("\"_served_unconsumed\""), "{err}");
    let mut headless = item(&["input"], &["_stray"]);
    let err = Heads::of(Vec::new())
        .apply(&mut headless, &Err(Missing::Scope))
        .unwrap_err();
    assert!(err.to_string().contains("\"_stray\""), "{err}");
}

#[test]
fn a_private_key_the_source_orders_is_served() {
    let it = applied(
        vec![],
        item(&["input", "_grid_override"], &["_grid_override"]),
    )
    .unwrap();
    assert_eq!(it.order, ["input", "_grid_override"]);
    let mut headless = item(&["input"], &[]);
    headless
        .subject
        .insert("extra".into(), Entry::Meta(Meta::Int(2)));
    Heads::of(Vec::new())
        .apply(&mut headless, &Err(Missing::Scope))
        .unwrap();
    assert_eq!(
        headless.order,
        ["input"],
        "a source without heads keeps its own order"
    );
}
