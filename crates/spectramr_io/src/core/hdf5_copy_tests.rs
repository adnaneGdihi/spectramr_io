use super::*;
use crate::core::hdf5_writer::{Attr as WAttr, Contents, Dataset, Text, plan, write_plan};
use crate::core::hdf5_writer_chunks::Filters;
use crate::core::strided::View;
use std::io::Cursor;

fn sample(tag: &str) -> std::path::PathBuf {
    let a: Vec<u8> = (0..24).collect();
    let b: Vec<u8> = (0..8).collect();
    let va = View::contiguous(&a, vec![2, 3], 4).unwrap();
    let vb = View::contiguous(&b, vec![4], 2).unwrap();
    let chunked = Storage::Chunked {
        chunks: Some(vec![1, 3]),
        filters: Filters {
            shuffle: true,
            deflate: Some(2),
        },
    };
    let datasets = [
        Dataset {
            name: "a",
            view: &va,
            dtype: DType::F32,
            big: false,
            storage: chunked,
        },
        Dataset {
            name: "g/h/b",
            view: &vb,
            dtype: DType::I16,
            big: false,
            storage: Storage::Contiguous,
        },
        Dataset {
            name: "reconstruction_rss",
            view: &vb,
            dtype: DType::I16,
            big: false,
            storage: Storage::Contiguous,
        },
    ];
    let strings = [Text {
        name: "s",
        value: b"caf\xc3\xa9",
        utf8: true,
    }];
    let names = [b"x".to_vec(), b"yy".to_vec()];
    let attrs = [
        (
            "note",
            WAttr::Text {
                value: b"hi",
                utf8: true,
            },
        ),
        (
            "names",
            WAttr::Texts {
                values: &names,
                utf8: true,
            },
        ),
        (
            "n",
            WAttr::Data {
                dtype: DType::I64,
                big: false,
                shape: &[],
                bytes: &7i64.to_le_bytes(),
            },
        ),
    ];
    let own = [(
        "a",
        vec![(
            "unit",
            WAttr::Text {
                value: b"mm",
                utf8: false,
            },
        )],
    )];
    let c = Contents {
        datasets: &datasets,
        strings: &strings,
        attrs: &attrs,
        object_attrs: &own,
        ..Contents::default()
    };
    let mut out = Cursor::new(Vec::new());
    write_plan(&mut out, &plan(&c).unwrap(), 1).unwrap();
    let dir = std::env::temp_dir().join(format!("hdf5_copy_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("s.h5");
    std::fs::write(&p, out.into_inner()).unwrap();
    p
}

fn names(t: &Tree) -> Vec<&str> {
    t.nodes.iter().map(|n| n.name.as_str()).collect()
}

#[test]
fn a_file_reads_back_with_groups_attributes_strings_and_storage() {
    let t = read_tree(
        &sample("all"),
        &Selection {
            drop_prefix: &[],
            drop: &[],
            replace: &[],
        },
    )
    .unwrap();
    assert_eq!(names(&t), ["a", "g/h/b", "reconstruction_rss", "s"]);
    let attrs: Vec<&str> = t.attrs.iter().map(Owned::name).collect();
    assert_eq!(attrs, ["n", "names", "note"]);
    let Value::Array {
        shape,
        bytes,
        storage,
        ..
    } = &t.nodes[0].value
    else {
        panic!()
    };
    assert_eq!((shape.clone(), bytes.len()), (vec![2, 3], 24));
    assert!(matches!(
        storage,
        Storage::Chunked {
            filters: Filters {
                shuffle: true,
                deflate: Some(2)
            },
            ..
        }
    ));
    assert!(matches!(&t.nodes[0].attrs[0], Owned::Text(n, v, false) if n == "unit" && v == b"mm"));
    assert!(matches!(&t.nodes[3].value, Value::Text(v, true) if v == "café".as_bytes()));
}

#[test]
fn drop_prefix_and_replace_select_members() {
    let drop = ["reconstruction_".to_string()];
    let sel = Selection {
        drop_prefix: &drop,
        drop: &[],
        replace: &["a"],
    };
    let t = read_tree(&sample("sel"), &sel).unwrap();
    assert_eq!(names(&t), ["a", "g/h/b", "s"]);
    assert_eq!(t.dropped, ["reconstruction_rss"]);
    assert!(matches!(t.nodes[0].value, Value::Replaced) && t.nodes[0].attrs.len() == 1);
}

#[test]
fn planted_selection_errors_name_the_dataset() {
    let p = sample("err");
    let e = read_tree(
        &p,
        &Selection {
            drop_prefix: &[],
            drop: &[],
            replace: &["nope"],
        },
    )
    .err()
    .unwrap();
    assert!(matches!(e, Error::Value(m) if m.contains("\"nope\"")));
    let drop = ["a".to_string()];
    let e = read_tree(
        &p,
        &Selection {
            drop_prefix: &drop,
            drop: &[],
            replace: &["a"],
        },
    )
    .err()
    .unwrap();
    assert!(matches!(e, Error::Value(m) if m.contains("outside drop_prefix")));
}
