//! `same_repetition` with nothing served from the other repetitions decodes the drawn link alone.
//! The snapshot route decodes the whole group, so it is the reference: same item for a healthy
//! group, with a repetition missing, and with one whose compressed data is damaged. The damaged
//! link going unnoticed when it is not drawn is what shows that only one was decoded.

use super::super::core::dtype::{DType, as_bytes};
use super::super::core::hdf5_writer::{Dataset, Filters, Storage, write};
use super::super::core::strided::View;
use super::super::datasets::family::{Key, Missing};
use super::super::datasets::index::Index;
use super::super::datasets::item::Item;
use super::super::rng::scope::DrawKey;
use super::super::sample::Meta;
use super::super::sample::subject::Entry;
use super::heads::{item_at, item_traced};
use super::heads_cross_tests::{Arm, SHAPE, SHIFTS_T, arm, bytes, files, options, single};
use num_complex::Complex;
use std::collections::HashSet;
use std::path::Path;

fn same_repetition(combine: &str, estimate: bool, random: bool) -> Arm {
    let mut o = options(("same_repetition", false, combine, estimate), None);
    if random {
        o.push(("input_repetition".into(), Meta::Str("random".into())));
        o.push(("pair_seed".into(), Meta::Int(5)));
    }
    arm(&o, None)
}

fn key(pass: i64) -> Key {
    Ok(DrawKey {
        root: "7".into(),
        pass,
        sample: "0".into(),
    })
}

fn index(paths: &[String], slice: Option<i64>) -> Index {
    Index {
        family: "m4raw_group".into(),
        options: Vec::new(),
        entries: vec![single(paths, &SHIFTS_T, slice)],
    }
}

fn image<'a>(i: &'a Item, k: &str) -> &'a super::super::sample::array::Array<'static> {
    match i.subject.get(k) {
        Some(Entry::Image(im)) => im.data(),
        other => panic!("{k} is {other:?}"),
    }
}

fn assert_same(got: &Item, want: &Item, tag: &str) {
    assert_eq!(got.order, want.order, "{tag}");
    assert!(got.subject.get("nex_shift_source").is_none(), "{tag}");
    for k in ["input", "target"] {
        assert_eq!(bytes(got, k), bytes(want, k), "{tag} {k}");
    }
    for k in got.subject.keys() {
        if let Some(Entry::Meta(m)) = got.subject.get(k) {
            let same = matches!(want.subject.get(k), Some(Entry::Meta(w)) if w == m);
            assert!(same, "{tag} {k}");
        }
    }
}

/// `path` rewritten as one deflate chunk per slice, each chunk's stream overwritten.
fn damage(path: &str) {
    let [s, c, h, w] = SHAPE;
    let k = vec![Complex::new(1.0f32, 2.0); s * c * h * w];
    let v = View::contiguous(as_bytes(&k), SHAPE.to_vec(), 8).unwrap();
    let d = Dataset {
        name: "kspace",
        view: &v,
        dtype: DType::C64,
        big: false,
        storage: Storage::Chunked {
            chunks: Some(vec![1, c, h, w]),
            filters: Filters {
                deflate: Some(4),
                ..Default::default()
            },
        },
    };
    write(std::fs::File::create(path).unwrap(), &[d], &[], 1).unwrap();
    let mut b = std::fs::read(path).unwrap();
    let at: Vec<usize> = (0..b.len() - 1)
        .filter(|&i| b[i] == 0x78 && (u16::from(b[i]) * 256 + u16::from(b[i + 1])) % 31 == 0)
        .collect();
    assert!(at.len() >= s, "the chunk streams were not found");
    for i in at {
        b[i] = 0;
    }
    std::fs::write(path, b).unwrap();
}

#[test]
fn the_hint_covers_the_drawn_link_alone_and_every_link_without_a_draw() {
    let paths = files("hinted", "T1", 47);
    let ix = index(&paths, None);
    let hinted = |a: &Arm, k: &Key| a.family.advise(0, &ix.entries[0], k).unwrap();
    let slab = std::fs::metadata(&paths[0]).unwrap().len();
    let (random, first) = (
        same_repetition("none", true, true),
        same_repetition("none", true, false),
    );
    let one = hinted(&first, &key(0));
    assert!(one > 0 && one <= slab, "{one} of a {slab} byte file");
    assert_eq!(hinted(&random, &key(0)), one);
    assert_eq!(hinted(&random, &Err(Missing::Scope)), 3 * one);
    // The hint opens only the link the item serves: with that file gone it fails, else it does not.
    let away = format!("{}.away", paths[1]);
    let healthy: Vec<Vec<u8>> = (0..8)
        .map(|p| {
            let got = item_at(random.family.as_ref(), &random.heads, &ix, 0, &key(p)).unwrap();
            bytes(&got, "input")
        })
        .collect();
    let second = index(&paths[1..], None);
    let second = item_at(first.family.as_ref(), &first.heads, &second, 0, &key(0)).unwrap();
    std::fs::rename(&paths[1], &away).unwrap();
    for (p, served) in healthy.iter().enumerate() {
        let hint = random.family.advise(0, &ix.entries[0], &key(p as i64));
        assert_eq!(
            hint.is_err(),
            *served == bytes(&second, "input"),
            "pass {p}"
        );
    }
    cleanup(&paths);
}

fn cleanup(paths: &[String]) {
    std::fs::remove_dir_all(Path::new(&paths[0]).parent().unwrap()).unwrap();
}

#[test]
fn the_drawn_link_alone_serves_what_the_whole_group_does() {
    let paths = files("drawn", "T1", 41);
    for missing in [false, true] {
        if missing {
            std::fs::remove_file(&paths[1]).unwrap();
        }
        for (combine, estimate, random) in [
            ("none", false, true),
            ("none", true, true),
            ("rss", true, true),
            ("none", true, false),
        ] {
            // Store shifts are refused for a group that loaded in part.
            if missing && !estimate {
                continue;
            }
            let a = same_repetition(combine, estimate, random);
            let mut drawn = HashSet::new();
            for (pass, slice) in (0..8).flat_map(|p| [(p, None), (p, Some(2))]) {
                let ix = index(&paths, slice);
                let tag = format!("{missing} {combine} {estimate} {random} {pass} {slice:?}");
                let got = item_at(a.family.as_ref(), &a.heads, &ix, 0, &key(pass)).unwrap();
                let (want, _) =
                    item_traced(a.family.as_ref(), &a.heads, &ix, 0, &key(pass)).unwrap();
                assert_same(&got, &want, &tag);
                assert_eq!(got.notes, want.notes, "{tag}");
                assert_eq!(got.notes.is_empty(), !missing, "{tag}");
                if combine == "none" {
                    let shared = image(&got, "input").shares_with(image(&got, "target"));
                    assert!(shared, "{tag}: normalized twice downstream");
                }
                if slice.is_none() {
                    drawn.insert(bytes(&got, "input"));
                }
            }
            assert_eq!(drawn.len() > 1, random, "{combine} {estimate}");
        }
    }
    cleanup(&paths);
}

#[test]
fn a_damaged_link_is_noted_only_when_drawn_and_never_changes_another_draw() {
    let paths = files("damaged", "T1", 43);
    let a = same_repetition("none", true, true);
    let healthy: Vec<Item> = (0..12)
        .map(|p| {
            item_at(
                a.family.as_ref(),
                &a.heads,
                &index(&paths, None),
                0,
                &key(p),
            )
            .unwrap()
        })
        .collect();
    let first = same_repetition("none", true, false);
    let ix = index(&paths[1..], None);
    let one = item_at(first.family.as_ref(), &first.heads, &ix, 0, &key(0)).unwrap();
    let one = bytes(&one, "input");
    damage(&paths[1]);
    let (mut met, mut unseen) = (0, 0);
    for (p, before) in healthy.iter().enumerate() {
        let (ix, k) = (index(&paths, None), key(p as i64));
        let got = item_at(a.family.as_ref(), &a.heads, &ix, 0, &k).unwrap();
        let (want, _) = item_traced(a.family.as_ref(), &a.heads, &ix, 0, &k).unwrap();
        assert_same(&got, &want, &format!("pass {p}"));
        assert!(!want.notes.is_empty(), "the snapshot route decodes it");
        if bytes(before, "input") == one {
            assert!(!got.notes.is_empty(), "pass {p} drew the damaged link");
            met += 1;
        } else {
            assert!(got.notes.is_empty(), "pass {p} decoded an undrawn link");
            assert_eq!(bytes(&got, "input"), bytes(before, "input"), "pass {p}");
            unseen += 1;
        }
    }
    assert!(met > 0 && unseen > 0, "met {met}, unseen {unseen}");
    cleanup(&paths);
}
