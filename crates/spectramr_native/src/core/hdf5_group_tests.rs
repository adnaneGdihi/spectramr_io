//! The chunked read against index arithmetic on the written array, for chunk shapes whose runs
//! along the last axis are narrower than a cache line (the grouped copy), as wide as one, and
//! partial at the end; filtered (cached blocks) and unfiltered (owned buffers) storage. The
//! column copy against the former per-element walk, with a planted near miss.

use super::dtype::DType;
use super::hdf5;
use super::hdf5_data::{Dim, read};
use super::hdf5_group::{Part, copy_group, group_len};
use super::hdf5_runs::rows;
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
fn a_group_spans_wide_rows_within_its_byte_cap() {
    assert_eq!(group_len(8, 147_456), 28);
    assert_eq!(group_len(8, 1000), 32);
    assert_eq!(group_len(16, 1000), 16);
    assert_eq!(group_len(8, 4 << 20), 1);
    assert_eq!(group_len(0, 0), 256);
}

type Box3<'a> = [&'a [u64]; 3];

/// The former per-element walk: element `i` of each part's row, one checked move at a time.
fn former(parts: &[Part<'_>], out: &mut [u8], dims: &[u64], count: &[u64], b: Box3<'_>) {
    let (s0, t0) = (b[0][3], b[1][3]);
    rows(dims, b[0], count, b[1], b[2], |w| {
        for i in 0..w.rows {
            let (s, t) = (w.s + i * w.s_step - s0, w.t + i * w.t_step - t0);
            for p in parts {
                let (a, d) = ((s + p.src_at) as usize * ES, (t + p.dst_at) as usize * ES);
                out[d..d + ES].copy_from_slice(&p.src[a..a + ES]);
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn column_parts_copy_as_the_former_walk_and_a_swapped_pair_is_seen() {
    let (dims, count) = ([3u64, 2, 9, 1], [3u64, 2, 9, 11]);
    let n = 3 * 2 * 9 * 11 * ES;
    let src: Vec<Vec<u8>> = (0..11)
        .map(|c| {
            (0..3 * 2 * 9 * ES)
                .map(|i| (i * 5 + c * 41) as u8)
                .collect()
        })
        .collect();
    let boxes = [
        ([0u64, 0, 0, 0], [0u64, 0, 0, 2], [3u64, 2, 9, 1]),
        ([1, 1, 2, 0], [1, 1, 2, 4], [2, 1, 6, 1]),
    ];
    for (so, dof, ext) in boxes {
        let first = dof[3] as usize;
        let parts: Vec<Part<'_>> = (first..first + 7)
            .map(|c| Part {
                src: &src[c],
                src_at: 0,
                dst_at: c as u64,
                ext: 1,
            })
            .collect();
        let (mut got, mut want) = (vec![0u8; n], vec![0u8; n]);
        copy_group(&parts, &mut got, ES, &dims, &count, (&so, &dof, &ext)).unwrap();
        former(&parts, &mut want, &dims, &count, [&so, &dof, &ext]);
        assert_eq!(got, want, "{so:?} {dof:?} {ext:?}");
        // A near miss: two adjacent columns written from each other's chunk.
        let mut swapped = parts;
        let (a, b) = (swapped[0].src, swapped[1].src);
        (swapped[0].src, swapped[1].src) = (b, a);
        let mut near = vec![0u8; n];
        copy_group(&swapped, &mut near, ES, &dims, &count, (&so, &dof, &ext)).unwrap();
        assert_ne!(near, want, "the comparison must see two columns swapped");
    }
}
