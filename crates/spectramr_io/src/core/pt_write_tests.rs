//! The writer through the crate's own reader: a payload written by `pt_write` reads back through
//! `pt_dict` with the same structure and bytes, and the refusals name what they refuse.

use super::dtype::DType;
use super::error::Error;
use super::pt_archive;
use super::pt_dict::{self, Out, OutKey};
use super::pt_dump::{Key, Node};
use super::pt_write::{self, TensorRef};
use super::reader::Reader;
use super::strided::View;
use std::path::PathBuf;

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("pt_write_{}_{name}", std::process::id()))
}

fn bytes_of(out: Out, path: &std::path::Path) -> Vec<u8> {
    let Out::Tensor(t) = out else {
        panic!("not a tensor")
    };
    let n = t.layout().nbytes().unwrap();
    let mut buf = vec![0u8; n];
    t.bind(path).unwrap().read_into(&mut buf).unwrap();
    buf
}

#[test]
fn a_payload_round_trips_through_the_reader() {
    let f: Vec<u8> = (0..6u32)
        .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
        .collect();
    let u: Vec<u8> = (0..4u32)
        .flat_map(|i| (60000 + i as u16).to_le_bytes())
        .collect();
    let (vf, vu) = (
        View::contiguous(&f, vec![2, 3], 4).unwrap(),
        View::contiguous(&u, vec![4], 2).unwrap(),
    );
    let refs = [
        TensorRef {
            view: &vf,
            dtype: DType::F32,
        },
        TensorRef {
            view: &vu,
            dtype: DType::U16,
        },
    ];
    let root = Node::Dict(vec![
        (Key::Str("maps".into()), Node::Tensor(0)),
        (Key::Int(7), Node::Tensor(1)),
        (
            Key::Str("meta".into()),
            Node::Dict(vec![
                (Key::Str("s".into()), Node::Str("m4raw".into())),
                (Key::Str("n".into()), Node::Int(-(1 << 40))),
                (Key::Str("x".into()), Node::Float(1.5)),
                (
                    Key::Str("l".into()),
                    Node::List(vec![Node::Int(1), Node::None, Node::Bool(true)]),
                ),
                (
                    Key::Str("t".into()),
                    Node::Tuple(vec![Node::Int(300), Node::Str("a".into())]),
                ),
            ]),
        ),
    ]);
    let path = temp("rt.pt");
    let stamp = pt_write::write(&path, &root, &refs).unwrap();
    assert_eq!(
        (stamp.tensors, stamp.archive.as_str()),
        (2, path.file_stem().unwrap().to_str().unwrap())
    );
    assert_eq!(stamp.bytes, std::fs::metadata(&path).unwrap().len());
    let Out::Dict(top) = pt_dict::read(&pt_archive::open(&path).unwrap(), None).unwrap() else {
        panic!("not a dict")
    };
    let mut it = top.into_iter();
    let (k, v) = it.next().unwrap();
    assert_eq!(k, OutKey::Str("maps".into()));
    assert_eq!(bytes_of(v, &path), f);
    let (k, v) = it.next().unwrap();
    assert_eq!(k, OutKey::Int(7));
    assert_eq!(bytes_of(v, &path), u);
    let (_, Out::Dict(meta)) = it.next().unwrap() else {
        panic!("no meta")
    };
    assert!(matches!(&meta[1], (_, Out::Int(n)) if *n == -(1 << 40)));
    assert!(matches!(&meta[3], (_, Out::List(l)) if l.len() == 3 && matches!(l[1], Out::None)));
    assert!(matches!(&meta[4], (_, Out::Tuple(t)) if matches!(t[0], Out::Int(300))));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_non_dict_root_and_a_wrong_item_size_are_refused_before_a_file_exists() {
    let path = temp("refused.pt");
    let e = pt_write::write(&path, &Node::Int(1), &[]).unwrap_err();
    assert!(matches!(e, Error::Type(m) if m.contains("dict payload")));
    let b = [0u8; 8];
    let v = View::contiguous(&b, vec![2], 4).unwrap();
    let refs = [TensorRef {
        view: &v,
        dtype: DType::F64,
    }];
    let e = pt_write::write(
        &path,
        &Node::Dict(vec![(Key::Str("a".into()), Node::Tensor(0))]),
        &refs,
    )
    .unwrap_err();
    assert!(matches!(e, Error::Value(m) if m.contains("float64")));
    assert!(!path.exists());
}

#[test]
fn the_archive_folder_is_the_stem() {
    let n = |s: &str| pt_write::archive_name(std::path::Path::new(s));
    assert_eq!(
        (n("/a/b/map.pt"), n("x.tar.pt"), n(".pt"), n("plain")),
        (
            "map".into(),
            "x.tar".into(),
            "archive".into(),
            "plain".into()
        )
    );
}
