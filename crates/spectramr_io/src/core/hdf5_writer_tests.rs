use super::super::hdf5_writer_chunks::guess_chunk;
use super::*;
use hdf5_reader::Hdf5File;
use std::io::Cursor;

fn bytes(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
}

fn file(datasets: &[Dataset], attrs: &[(&str, &str)]) -> Vec<u8> {
    let attrs: Vec<(&str, Attr)> = attrs
        .iter()
        .map(|(k, v)| {
            let a = Attr::Text {
                value: v.as_bytes(),
                utf8: true,
            };
            (*k, a)
        })
        .collect();
    let mut c = Cursor::new(Vec::new());
    write(&mut c, datasets, &attrs, 2).unwrap();
    c.into_inner()
}

fn chunked(chunks: Option<Vec<usize>>, shuffle: bool, deflate: Option<u32>) -> Storage {
    Storage::Chunked {
        chunks,
        filters: Filters { shuffle, deflate },
    }
}

#[test]
fn the_superblock_ends_the_file_and_names_the_root() {
    let data = bytes(24);
    let v = View::contiguous(&data, vec![2, 3], 4).unwrap();
    let d = Dataset {
        name: "x",
        view: &v,
        dtype: DType::F32,
        big: false,
        storage: Storage::Contiguous,
    };
    let f = file(&[d], &[]);
    let eof = u64::from_le_bytes(f[28..36].try_into().unwrap());
    assert_eq!(eof, f.len() as u64);
    let h5 = Hdf5File::from_vec(f).unwrap();
    assert_eq!(h5.dataset("x").unwrap().read_raw_bytes().unwrap(), data);
}

#[test]
fn every_storage_reads_back_through_the_library_reader() {
    let data = bytes(4 * 37 * 29 * 8);
    let v = View::contiguous(&data, vec![4, 37, 29], 8).unwrap();
    let cases = [
        Storage::Contiguous,
        chunked(None, false, Some(1)),
        chunked(Some(vec![1, 37, 29]), true, Some(1)),
        chunked(Some(vec![3, 5, 7]), true, None),
        chunked(Some(vec![1, 1, 1]), false, Some(0)),
    ];
    for s in cases {
        let d = Dataset {
            name: "k",
            view: &v,
            dtype: DType::C64,
            big: false,
            storage: s,
        };
        let h5 = Hdf5File::from_vec(file(&[d], &[])).unwrap();
        assert_eq!(h5.dataset("k").unwrap().read_raw_bytes().unwrap(), data);
    }
}

#[test]
fn a_permuted_view_is_written_in_its_own_c_order() {
    let data = bytes(6 * 4);
    let v = View::contiguous(&data, vec![2, 3], 4).unwrap().reversed();
    let mut want = vec![0u8; data.len()];
    v.gather(0, &mut want);
    for s in [
        Storage::Contiguous,
        chunked(Some(vec![2, 1]), true, Some(6)),
    ] {
        let d = Dataset {
            name: "t",
            view: &v,
            dtype: DType::I32,
            big: false,
            storage: s,
        };
        let h5 = Hdf5File::from_vec(file(&[d], &[])).unwrap();
        assert_eq!(h5.dataset("t").unwrap().read_raw_bytes().unwrap(), want);
    }
}

#[test]
fn str_attributes_read_back_including_the_empty_one() {
    let data = bytes(1);
    let v = View::contiguous(&data, vec![], 1).unwrap();
    let d = Dataset {
        name: "s",
        view: &v,
        dtype: DType::U8,
        big: false,
        storage: Storage::Contiguous,
    };
    let attrs = [
        ("rung", "R4"),
        ("empty", ""),
        ("json", "{\"a\": [1, 2]}"),
        ("é", "ü"),
    ];
    let f = file(&[d], &attrs);
    let h5 = Hdf5File::from_vec(f.clone()).unwrap();
    let root = h5.root_group().unwrap();
    for (name, want) in attrs {
        let a = root.attribute(name).unwrap();
        assert_eq!(a.read_vlen_string(&f, 8).unwrap(), want, "{name}");
    }
}

#[test]
fn guess_chunk_matches_h5py_on_pinned_shapes() {
    // h5py._hl.filters.guess_chunk(shape, None, item), h5py 3.16.
    let cases: [(&[usize], usize, &[usize]); 5] = [
        (&[4, 5, 6], 8, &[4, 5, 6]),
        (&[0, 5], 4, &[512, 5]),
        (&[16, 320, 320], 8, &[2, 40, 80]),
        (&[320, 320, 32], 1, &[40, 80, 8]),
        (&[640, 368], 4, &[80, 46]),
    ];
    for (shape, item, want) in cases {
        assert_eq!(guess_chunk(shape, item).unwrap(), want, "{shape:?}");
    }
    assert!(guess_chunk(&[], 4).is_err());
}

#[test]
fn bad_requests_raise_before_any_byte_is_written() {
    let data = bytes(16);
    let v = View::contiguous(&data, vec![4], 4).unwrap();
    let ds = |name, dtype, storage| Dataset {
        name,
        view: &v,
        dtype,
        big: false,
        storage,
    };
    let bad = [
        vec![ds("a/", DType::F32, Storage::Contiguous)],
        vec![
            ds("a", DType::F32, Storage::Contiguous),
            ds("a/b", DType::F32, Storage::Contiguous),
        ],
        vec![ds("", DType::F32, Storage::Contiguous)],
        vec![
            ds("a", DType::F32, Storage::Contiguous),
            ds("a", DType::F32, Storage::Contiguous),
        ],
        vec![ds("a", DType::BF16, Storage::Contiguous)],
        vec![ds("a", DType::F32, chunked(Some(vec![5]), false, None))],
        vec![ds("a", DType::F32, chunked(Some(vec![0]), false, None))],
        vec![ds("a", DType::F32, chunked(Some(vec![1, 1]), false, None))],
        vec![ds("a", DType::F32, chunked(None, false, Some(10)))],
    ];
    for b in bad {
        let mut c = Cursor::new(Vec::new());
        assert!(write(&mut c, &b, &[], 1).is_err());
        assert!(c.into_inner().is_empty());
    }
}

#[test]
fn a_gzip_level_past_nine_is_named_as_h5py_names_it() {
    let data = bytes(16);
    let v = View::contiguous(&data, vec![4], 4).unwrap();
    let d = Dataset {
        name: "a",
        view: &v,
        dtype: DType::F32,
        big: false,
        storage: chunked(None, false, Some(10)),
    };
    let e = write(&mut Cursor::new(Vec::new()), &[d], &[], 1).unwrap_err();
    assert!(e.to_string().ends_with("from 0-9, not 10"), "{e}");
}

#[test]
fn a_heap_string_past_u32_is_refused_by_length_alone() {
    assert!(text_len("s", u32::MAX as usize).is_ok());
    let e = text_len("s", u32::MAX as usize + 1).unwrap_err();
    assert!(e.to_string().contains("4 GiB"), "{e}");
}
