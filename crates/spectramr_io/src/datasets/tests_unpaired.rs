//! `volume` layout `unpaired`: A walked in order and B drawn per item, keyed on (root, pass, item) and
//! refused outside a draw scope; the images against a scalar reference, the NaN skip, the draw's
//! spread over the B pool, thread independence and the refusals.

use super::super::core::error::Error;
use super::super::sample::{Entry as Slot, Meta};
use super::super::transforms::stage::DrawKey;
use super::family::Key;
use super::index::{Entry, Index};
use super::tests_files::{
    index, indices, item, nifti, no_scope, one_vs_four, options as base_options, scratch, val,
};

/// The common options under `volume` with `layout` picking `unpaired` (formerly `unpaired_domain`).
fn options(extra: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o = base_options(extra);
    o.push(("layout".into(), Meta::Str("unpaired".into())));
    o
}

const SHAPE: [usize; 3] = [4, 3, 2];

fn key(root: &str, pass: i64) -> Key {
    Ok(DrawKey {
        root: root.into(),
        pass,
        sample: "ignored".into(),
    })
}

fn pools(tag: &str, na: usize, nb: usize, nan_a: &[usize]) -> Index {
    let d = scratch(tag);
    let mut entries = Vec::new();
    for (group, n, base) in [("a", na, 0.0f32), ("b", nb, 100.0)] {
        for k in 0..n {
            let bad = group == "a" && nan_a.contains(&k);
            let f = move |i: &[usize]| {
                if bad && i == &[1, 1, 1][..] {
                    f32::NAN
                } else {
                    val(i) + base + 10.0 * k as f32
                }
            };
            let mut e = Entry::new(nifti(&d.join(format!("{group}{k}.nii")), &SHAPE, &f), None);
            e.group = group.into();
            entries.push(e);
        }
    }
    let o = options(&[("max_skip_attempts", Meta::Int(3))]);
    index("volume", o, entries)
}

fn pos(it: &super::item::Item, name: &str) -> usize {
    match it.subject.get(name) {
        Some(Slot::Meta(Meta::Int(k))) => *k as usize,
        other => panic!("{name}: {other:?}"),
    }
}

fn values(it: &super::item::Item, name: &str) -> Vec<f32> {
    it.subject
        .image(name)
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec()
}

/// `NiftiStrategy.load` of a 3-D file holding `val + offset`: `(1, X, Y, Z)`.
fn reference(offset: f32) -> Vec<f32> {
    indices(&SHAPE, true)
        .iter()
        .map(|i| val(i) + offset)
        .collect()
}

#[test]
fn a_draw_outside_a_draw_scope_raises() {
    let idx = pools("unp_scope", 2, 3, &[]);
    match item(&idx, 0, &no_scope()) {
        Err(Error::Runtime(m)) => assert!(
            m.contains("no spectramr.data.plane.draw_scope is active"),
            "{m}"
        ),
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn a_walks_in_order_b_is_drawn_and_both_are_read_as_the_owner() {
    let idx = pools("unp_items", 3, 4, &[]);
    for i in 0..7 {
        let it = item(&idx, i % 3, &key("11", 0)).unwrap();
        assert_eq!(it.order, ["input", "target", "a_entry", "b_entry"]);
        let (a, b) = (pos(&it, "a_entry"), pos(&it, "b_entry"));
        assert_eq!(a, i % 3);
        assert!(b < 4);
        assert_eq!(
            it.subject.image("input").unwrap().data().shape(),
            [1, 4, 3, 2]
        );
        assert_eq!(values(&it, "input"), reference(10.0 * a as f32));
        assert_eq!(values(&it, "target"), reference(100.0 + 10.0 * b as f32));
    }
}

#[test]
fn the_draw_is_keyed_on_root_pass_and_item_only() {
    let idx = pools("unp_keys", 40, 6, &[]);
    let draws = |k: &Key| -> Vec<usize> {
        (0..40)
            .map(|i| pos(&item(&idx, i, k).unwrap(), "b_entry"))
            .collect()
    };
    let base = draws(&key("5", 0));
    let mut other_sample = key("5", 0).unwrap();
    other_sample.sample = "elsewhere".into();
    assert_eq!(draws(&Ok(other_sample)), base);
    assert_ne!(draws(&key("5", 1)), base);
    assert_ne!(draws(&key("6", 0)), base);
}

#[test]
fn the_draw_spreads_uniformly_over_the_b_pool() {
    let idx = pools("unp_spread", 1, 5, &[]);
    let mut counts = [0usize; 5];
    for pass in 0..2000 {
        counts[pos(&item(&idx, 0, &key("9", pass)).unwrap(), "b_entry")] += 1;
    }
    // 400 expected per entry; 80 is above four standard deviations (sqrt(2000 * 0.2 * 0.8) = 18).
    assert!(counts.iter().all(|&c| c.abs_diff(400) < 80), "{counts:?}");
}

#[test]
fn a_nan_moves_a_on_and_notes_it_and_too_many_raise() {
    let idx = pools("unp_nan", 3, 2, &[0]);
    let it = item(&idx, 0, &key("3", 0)).unwrap();
    assert_eq!(pos(&it, "a_entry"), 1);
    assert_eq!(it.notes.len(), 1);
    assert!(it.notes[0].starts_with("[DATA CORRUPTION] NaN detected in loaded input: "));
    assert!(it.notes[0].contains("a0.nii\n  NaN count: 1/24"));
    let all = pools("unp_nan_all", 2, 2, &[0, 1]);
    match item(&all, 1, &key("3", 0)) {
        Err(Error::Runtime(m)) => assert_eq!(m, "no NaN-free unpaired draw after 3 attempts"),
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn one_and_four_threads_serve_the_same_bytes() {
    let idx = pools("unp_threads", 8, 5, &[]);
    one_vs_four(&idx, 8, &key("21", 2), "target");
}

#[test]
fn missing_files_bad_options_and_bad_pools_raise() {
    let mut idx = pools("unp_bad", 2, 2, &[]);
    idx.entries[0].path.push_str(".absent");
    assert!(item(&idx, 0, &key("1", 0)).is_err());
    let mut no_b = pools("unp_no_b", 2, 1, &[]);
    no_b.entries[2].group = "a".into();
    assert!(matches!(item(&no_b, 0, &key("1", 0)), Err(Error::Value(_))));
    let mut opt = pools("unp_opt", 1, 1, &[]);
    opt.options.retain(|(k, _)| k != "max_skip_attempts");
    assert!(item(&opt, 0, &key("1", 0)).is_err());
    let mut neg = pools("unp_neg", 1, 1, &[]);
    neg.options.retain(|(k, _)| k != "max_skip_attempts");
    neg.options
        .push(("max_skip_attempts".into(), Meta::Int(-1)));
    assert!(matches!(
        item(&neg, 0, &key("1", 0)),
        Err(Error::Value(m)) if m.contains("max_skip_attempts")
    ));
    assert!(matches!(
        item(&pools("unp_range", 2, 2, &[]), 2, &key("1", 0)),
        Err(Error::Index(_))
    ));
}
