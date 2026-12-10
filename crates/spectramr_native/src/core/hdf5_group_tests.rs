//! The chunked read against index arithmetic on the written array, for chunk shapes whose runs
//! along the last axis are narrower than a cache line (the grouped copy), as wide as one, and
//! partial at the end; filtered (cached blocks) and unfiltered (owned buffers) storage.

use super::dtype::DType;
use super::hdf5;
use super::hdf5_data::{Dim, read};
use super::hdf5_group::group_len;
use super::hdf5_writer::{Dataset, Filters, Storage, write};
use super::strided::View;
use std::io::Cursor;

const SHAPE: [usize; 4] = [5, 3, 7, 12];
const ES: usize = 8;

fn data() -> Vec<u8> {
    let n: usize = SHAPE.iter().product::<usize>() * ES;
    (0..n).map(|i| (i * 13 + i / 97) as u8).collect()
}

fn write_file(tag: &str, chunks: Vec<usize>, filters: Filters, bytes: &[u8]) -> String {
    let v = View::contiguous(bytes, SHAPE.to_vec(), ES).unwrap();
    let d = Dataset {
        name: "kspace",
        view: &v,
        dtype: DType::C64,
        big: false,
        storage: Storage::Chunked {
            chunks: Some(chunks),
            filters,
        },
    };
    let mut c = Cursor::new(Vec::new());
    write(&mut c, &[d], &[], 1).unwrap();
    let p = std::env::temp_dir().join(format!("k_group_{}_{tag}.h5", std::process::id()));
    std::fs::write(&p, c.into_inner()).unwrap();
    p.to_str().unwrap().to_string()
}

/// The box `sel` of the C-ordered `SHAPE` array `bytes`, element by element.
fn expected(bytes: &[u8], sel: &[(usize, usize); 4]) -> Vec<u8> {
    let mut out = vec![];
    for a in sel[0].0..sel[0].0 + sel[0].1 {
        for b in sel[1].0..sel[1].0 + sel[1].1 {
            for c in sel[2].0..sel[2].0 + sel[2].1 {
                for d in sel[3].0..sel[3].0 + sel[3].1 {
                    let i = ((a * SHAPE[1] + b) * SHAPE[2] + c) * SHAPE[3] + d;
                    out.extend_from_slice(&bytes[i * ES..(i + 1) * ES]);
                }
            }
        }
    }
    out
}

#[test]
fn narrow_wide_and_partial_chunks_read_every_box_as_index_arithmetic() {
    let bytes = data();
    let chunked = [
        vec![5, 3, 7, 1],
        vec![2, 3, 4, 2],
        vec![5, 1, 7, 5],
        vec![1, 3, 7, 12],
    ];
    let filters = [(false, None), (true, Some(4))];
    let sels: [[(usize, usize); 4]; 6] = [
        [(0, 5), (0, 3), (0, 7), (0, 12)],
        [(2, 1), (0, 3), (0, 7), (0, 12)],
        [(0, 5), (1, 2), (3, 4), (1, 10)],
        [(4, 1), (2, 1), (6, 1), (0, 12)],
        [(1, 3), (0, 3), (2, 5), (5, 7)],
        [(0, 5), (0, 3), (0, 7), (11, 1)],
    ];
    for (ci, chunks) in chunked.iter().enumerate() {
        for (fi, &(shuffle, deflate)) in filters.iter().enumerate() {
            let f = Filters { shuffle, deflate };
            let path = write_file(&format!("{ci}_{fi}"), chunks.clone(), f, &bytes);
            let open = hdf5::open(&path).unwrap();
            let plan = open.plan(&path, Some("kspace")).unwrap();
            for sel in &sels {
                let dims: Vec<Dim> = sel
                    .iter()
                    .map(|&(s, c)| Dim {
                        start: s as u64,
                        count: c as u64,
                    })
                    .collect();
                let mut out = vec![0u8; sel.iter().map(|x| x.1).product::<usize>() * ES];
                read(&open.file, open.id, &plan, &dims, &mut out).unwrap();
                assert_eq!(
                    out,
                    expected(&bytes, sel),
                    "chunks {chunks:?} filters {fi} sel {sel:?}"
                );
            }
            std::fs::remove_file(&path).unwrap();
        }
    }
}

#[test]
fn a_group_holds_a_cache_line_of_runs_within_its_byte_cap() {
    assert_eq!(group_len(8, 147_456), 8);
    assert_eq!(group_len(16, 1000), 4);
    assert_eq!(group_len(64, 1000), 1);
    assert_eq!(group_len(8, 4 << 20), 1);
    assert_eq!(group_len(0, 0), 64);
}
