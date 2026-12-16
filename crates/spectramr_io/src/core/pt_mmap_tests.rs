//! A mapped view addresses the file's own bytes: the storage the writer laid down is reachable at
//! the view's pointer with no read, and a tensor that cannot be mapped is refused.

use super::dtype::DType;
use super::error::Error;
use super::pt_archive;
use super::pt_dict::{self, Out};
use super::pt_dump::{Key, Node};
use super::pt_mmap::Mapping;
use super::pt_write::{self, TensorRef};
use super::strided::View;

#[test]
fn a_view_points_at_the_stored_storage_bytes() {
    let f: Vec<u8> = (0..6u32)
        .flat_map(|i| (i as f32 + 0.25).to_le_bytes())
        .collect();
    let v = View::contiguous(&f, vec![2, 3], 4).unwrap();
    let refs = [TensorRef {
        view: &v,
        dtype: DType::F32,
    }];
    let root = Node::Dict(vec![(Key::Str("w".into()), Node::Tensor(0))]);
    let path = std::env::temp_dir().join(format!("pt_mmap_{}.pt", std::process::id()));
    pt_write::write(&path, &root, &refs).unwrap();
    let Out::Dict(top) = pt_dict::read(&pt_archive::open(&path).unwrap(), None).unwrap() else {
        panic!("not a dict")
    };
    let Some((_, Out::Tensor(t))) = top.into_iter().next() else {
        panic!("no tensor")
    };
    let map = Mapping::open(&path).unwrap();
    let view = t.view(&map, &path).unwrap();
    assert_eq!(
        (view.shape.as_slice(), view.strides.as_slice()),
        (&[2, 3][..], &[3, 1][..])
    );
    // SAFETY: the view checked 6 aligned f32 elements inside the live mapping.
    let got = unsafe { std::slice::from_raw_parts(view.ptr(), f.len()) };
    assert_eq!(got, f.as_slice());
    assert!(matches!(
        Mapping::open(&path.with_extension("none")),
        Err(Error::Io(_))
    ));
    std::fs::remove_file(&path).unwrap();
}
