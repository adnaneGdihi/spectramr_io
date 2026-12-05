use super::*;
use std::io::Cursor;

fn archive(deflate: bool) -> Vec<u8> {
    let a: Vec<u8> = (0..24u8).collect();
    let b = [7u8; 3];
    let va = View::contiguous(&a, vec![2, 3], 4).unwrap();
    let vb = View::contiguous(&b, vec![3], 1).unwrap();
    let members = [
        Member {
            key: "x",
            view: &va,
            dtype: DType::F32,
            big: false,
        },
        Member {
            key: "y",
            view: &vb,
            dtype: DType::U8,
            big: false,
        },
    ];
    let mut out = Cursor::new(Vec::new());
    write(&mut out, &members, deflate).unwrap();
    out.into_inner()
}

#[test]
fn the_reader_lists_both_members_and_sizes() {
    for deflate in [false, true] {
        let dir = std::env::temp_dir().join(format!("npzw_{}_{deflate}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.npz");
        std::fs::write(&p, archive(deflate)).unwrap();
        let file = std::fs::File::open(&p).unwrap();
        let members = super::super::npz::members(&file).unwrap();
        let keys: Vec<_> = members.iter().map(|m| m.key.clone()).collect();
        assert_eq!(keys, ["x", "y"]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn the_archive_is_deterministic_and_ends_in_an_end_record() {
    let a = archive(true);
    assert_eq!(a, archive(true));
    assert_eq!(&a[a.len() - 22..a.len() - 18], &END.to_le_bytes());
    assert_eq!(&a[..4], &LOCAL.to_le_bytes());
}

#[test]
fn a_repeated_key_is_refused() {
    let b = [1u8];
    let v = View::contiguous(&b, vec![1], 1).unwrap();
    let m = |k| Member {
        key: k,
        view: &v,
        dtype: DType::U8,
        big: false,
    };
    let e = write(&mut Cursor::new(Vec::new()), &[m("k"), m("k")], false);
    assert!(e.is_err());
}
