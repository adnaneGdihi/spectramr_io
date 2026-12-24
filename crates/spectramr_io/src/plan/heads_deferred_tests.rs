//! An index that leaves its coil head to the caller: the raw item put through the stage it names
//! is the item the index serves with its head, per source and layout (fastMRI modes; M4Raw single
//! route, cross-contrast `stacked` with its coil split and `separate` with its self-referenced
//! key). Planted: a head whose item something else reads, or that another head follows, is
//! refused; a linked name missing from the stage's keys raises.

use super::super::core::error::Error;
use super::super::datasets::family::{Key, Missing};
use super::super::datasets::item::{Item, Link};
use super::super::datasets::sources::parse_with_heads;
use super::super::sample::Meta;
use super::super::sample::args::Args;
use super::super::sample::subject::Entry;
use super::super::transforms::stage::StageCtx;
use super::super::transforms::stage_kinds::row;
use super::heads::{coil_tail, open};
use super::heads_cross_tests::{
    SHAPE, SHIFTS_T, arm, bytes, cross, files, options, served, single,
};
use super::heads_deferred::{DEFERRED, Tail};

fn deferred(o: &[(String, Meta)]) -> Vec<(String, Meta)> {
    let mut o = o.to_vec();
    o.push((DEFERRED.to_owned(), Meta::Bool(true)));
    o
}

fn run(tail: &Tail, item: &mut Item) {
    // The caller holds every link as an image of its own.
    for l in &item.links {
        let of = item.subject.image(&l.of).unwrap().clone();
        item.subject.insert(l.name.clone(), Entry::Image(of));
    }
    let r = row(tail.stage).unwrap();
    let args = Args::new(r.build.spec, &tail.options).unwrap();
    let stage = (r.build.make)(&args).unwrap();
    args.finish().unwrap();
    let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
    stage.apply(&mut item.subject, &mut ctx).unwrap();
}

fn m4raw(case: (&str, bool, &str, bool), layout: Option<&str>, pe: bool) {
    let mut o = options(case, layout);
    if pe {
        o.push(("phase_encode_axis".into(), Meta::Int(-1)));
    }
    let tag = format!("defer_{}_{pe}", layout.unwrap_or("single"));
    let (src, tgt) = (files(&tag, "T1", 11), files(&tag, "T2", 41));
    let e = match layout {
        None => single(&tgt, &SHIFTS_T, Some(2)),
        Some(_) => cross(&src, &tgt, Some(2)),
    };
    let want = served(&arm(&o, None), &e).unwrap();
    let tail = coil_tail("m4raw_group", &o).unwrap().unwrap();
    let (family, heads) = open("m4raw_group", &deferred(&o)).unwrap();
    assert_eq!(heads.deferred(), Some(&tail));
    let key: Key = Err(Missing::Scope);
    let mut got = family.item(0, &e, &key).unwrap();
    heads.apply(&mut got, &key).unwrap();
    assert_eq!(
        got.subject.image("input").unwrap().shape()[1],
        SHAPE[1] * (1 + usize::from(layout == Some("stacked")))
    );
    assert_eq!(
        got.order.contains(&"_coil_split".to_owned()),
        layout == Some("stacked")
    );
    assert!(!got.order.contains(&"acquired_pe_support".to_owned()));
    run(&tail, &mut got);
    let mut names = want.order.clone();
    names.retain(|n| want.links.iter().all(|l| l.name != *n));
    for n in &names {
        match want.subject.get(n).unwrap() {
            Entry::Image(im) => {
                assert_eq!(bytes(&got, n), bytes(&want, n), "{layout:?} {n}");
                assert_eq!(im.shape(), got.subject.image(n).unwrap().shape(), "{n}");
            }
            _ => assert!(got.subject.contains(n), "{n}"),
        }
    }
    for l in &want.links {
        assert_eq!(
            bytes(&got, &l.name),
            bytes(&want, &l.of),
            "{} is {}",
            l.name,
            l.of
        );
    }
    assert!(!got.subject.contains("_coil_split"));
}

#[test]
fn the_m4raw_item_and_its_stage_give_the_combined_item() {
    let case = ("complex_mean", false, "rss", false);
    m4raw(case, None, false);
    m4raw(case, None, true);
    m4raw(case, Some("stacked"), false);
    m4raw(case, Some("separate"), false);
    m4raw(("same_repetition", false, "rss", false), None, false);
}

fn fastmri(method: &str) -> Vec<(String, Meta)> {
    let s = |v: &str| Meta::Str(v.into());
    vec![
        ("precision".into(), s("single")),
        ("compute".into(), Meta::None),
        ("head.CoilCombineTransform.method".into(), s(method)),
        (
            "head.CoilCombineTransform.pairing".into(),
            s("slice_interleave"),
        ),
    ]
}

#[test]
fn the_fastmri_item_and_its_stage_give_the_combined_item() {
    let path = &files("defer_fastmri", "T1", 5)[0];
    for method in ["rss", "rss_image", "flatten", "magnitude"] {
        for slice in [None, Some(1)] {
            let o = fastmri(method);
            let e = super::super::datasets::index::Entry::new(path.clone(), slice);
            let name = "universal_fastmri_h5";
            let (key, one): (Key, _) = (Err(Missing::Scope), open(name, &o).unwrap());
            let mut want = one.0.item(0, &e, &key).unwrap();
            one.1.apply(&mut want, &key).unwrap();
            let (family, heads) = open(name, &deferred(&o)).unwrap();
            let mut got = family.item(0, &e, &key).unwrap();
            heads.apply(&mut got, &key).unwrap();
            assert_eq!(got.order, want.order);
            assert_eq!(got.subject.image("kspace").unwrap().shape()[0], SHAPE[1]);
            run(heads.deferred().unwrap(), &mut got);
            for k in ["kspace", "input", "target"] {
                assert_eq!(
                    bytes(&got, k),
                    bytes(&want, "kspace"),
                    "{method} {slice:?} {k}"
                );
            }
        }
    }
}

#[test]
fn an_index_whose_head_changes_nothing_leaves_none() {
    assert_eq!(
        coil_tail("universal_fastmri_h5", &fastmri("none")).unwrap(),
        None
    );
    let o = options(("complex_mean", false, "none", false), None);
    assert_eq!(coil_tail("m4raw_group", &o).unwrap(), None);
    let e = open("m4raw_group", &deferred(&o))
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("runs no coil head"), "{e}");
}

#[test]
fn a_head_whose_item_is_read_again_is_refused() {
    let mut maps = fastmri("rss");
    maps.push(("coil_maps".into(), Meta::Bool(true)));
    let e = coil_tail("universal_fastmri_h5", &maps).unwrap_err();
    assert!(
        matches!(&e, Error::Unsupported(m) if m.contains("coil-map store")),
        "{e}"
    );
    let twice = coil_tail("universal_fastmri_h5", &deferred(&fastmri("rss"))).unwrap_err();
    assert!(twice.to_string().contains("already"), "{twice}");
    // A head that another follows: the fastMRI row's own, with one more behind it.
    let (family, mut given) = parse_with_heads("universal_fastmri_h5", &fastmri("rss")).unwrap();
    given.push(("ConcatRole", Vec::new()));
    let e = Tail::of("x", family.as_ref(), &given).unwrap_err();
    assert!(e.to_string().contains("ConcatRole runs after it"), "{e}");
}

#[test]
fn a_linked_name_the_stage_would_leave_raw_raises() {
    let tail = coil_tail("universal_fastmri_h5", &fastmri("rss"))
        .unwrap()
        .unwrap();
    let path = &files("defer_link", "T1", 5)[0];
    let e = super::super::datasets::index::Entry::new(path.clone(), Some(0));
    let (family, _) = open("universal_fastmri_h5", &fastmri("rss")).unwrap();
    let mut item = family.item(0, &e, &Err(Missing::Scope)).unwrap();
    tail.leave(&mut item).unwrap();
    item.links.push(Link::shared("measured_kspace", "kspace"));
    let e = tail.leave(&mut item).unwrap_err().to_string();
    assert!(
        e.contains("measured_kspace") && e.contains("every coil"),
        "{e}"
    );
}
