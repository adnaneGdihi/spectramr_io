//! Pure-Rust checks of the HDF5 data path; the h5py oracle tests are native/tests/test_hdf5.py.

use super::hdf5::{DType, Error, Layout, Plan, elem_of, storage};
use super::hdf5_data::{Dim, read};
use super::hdf5_filters::unshuffle;
use super::read_cache::FileId;
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::messages::external_files::ExternalFilesMessage;
use hdf5_reader::messages::shared::SharedMessage;
use hdf5_reader::{ByteOrder, CompoundField, Datatype};
use std::collections::HashMap;

fn shuffle(src: &[u8], es: usize) -> Vec<u8> {
    let n = src.len() / es;
    let mut out = src.to_vec();
    for i in 0..n {
        for b in 0..es {
            out[b * n + i] = src[i * es + b];
        }
    }
    out
}

#[test]
fn unshuffle_inverts_shuffle_for_every_width_and_tail() {
    for es in [1usize, 2, 3, 4, 8, 16] {
        for n in [0usize, 1, 31, 32, 33, 1000] {
            let data: Vec<u8> = (0..n * es + 3).map(|i| (i * 37 % 251) as u8).collect();
            let mut back = vec![0u8; data.len()];
            unshuffle(&shuffle(&data, es), &mut back, es);
            assert_eq!(back, data, "es={es} n={n}");
        }
    }
}

#[test]
fn planted_unshuffle_with_wrong_width_differs() {
    let data: Vec<u8> = (0..800u32).map(|i| (i % 251) as u8).collect();
    let mut back = vec![0u8; data.len()];
    unshuffle(&shuffle(&data, 8), &mut back, 4);
    assert_ne!(back, data);
}

fn f(size: u8, order: ByteOrder) -> Datatype {
    Datatype::FloatingPoint {
        size,
        byte_order: order,
    }
}

fn complex(names: [&str; 2], offs: [u64; 2], w: u8, size: u32) -> Datatype {
    let field = |k: usize| CompoundField {
        name: names[k].into(),
        byte_offset: offs[k] as u32,
        datatype: f(w, ByteOrder::LittleEndian),
    };
    Datatype::Compound {
        size,
        fields: vec![field(0), field(1)],
    }
}

#[test]
fn h5py_complex_compounds_are_admitted() {
    assert_eq!(
        elem_of(&complex(["r", "i"], [0, 4], 4, 8)).unwrap(),
        DType::C64
    );
    assert_eq!(
        elem_of(&complex(["r", "i"], [0, 8], 8, 16)).unwrap(),
        DType::C128
    );
    assert_eq!(elem_of(&f(4, ByteOrder::LittleEndian)).unwrap(), DType::F32);
    assert_eq!(elem_of(&f(2, ByteOrder::LittleEndian)).unwrap(), DType::F16);
}

#[test]
fn planted_compound_and_byte_order_violations_raise() {
    let planted = [
        complex(["i", "r"], [0, 4], 4, 8),   // swapped field order
        complex(["r", "i"], [4, 0], 4, 8),   // swapped offsets
        complex(["r", "i"], [0, 4], 4, 12),  // padded compound
        complex(["re", "im"], [0, 4], 4, 8), // other names
        f(4, ByteOrder::BigEndian),
        f(2, ByteOrder::BigEndian),
        complex(["r", "i"], [0, 2], 2, 4), // half-precision complex: no numpy dtype
    ];
    for dt in planted {
        assert!(
            matches!(elem_of(&dt), Err(Error::Unsupported(_))),
            "{dt:?} was admitted"
        );
    }
}

fn compact(shape: Vec<u64>) -> Plan {
    let n: u64 = shape.iter().product();
    Plan {
        name: "/x".into(),
        shape,
        elem: DType::U16,
        layout: Layout::Compact((0..n as u16).flat_map(|v| v.to_le_bytes()).collect()),
        filters: vec![],
        fill: Some(vec![0, 0]),
        attrs: vec![],
    }
}

fn values(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

#[test]
fn box_selection_matches_index_arithmetic() {
    let plan = compact(vec![3, 4, 5]);
    let sel = [
        Dim { start: 1, count: 2 },
        Dim { start: 1, count: 2 },
        Dim { start: 2, count: 3 },
    ];
    let mut out = vec![0u8; 2 * 2 * 3 * 2];
    let file = std::fs::File::open("/dev/null").unwrap();
    read(&file, FileId::of(&file).unwrap(), &plan, &sel, &mut out).unwrap();
    let want: Vec<u16> = (1..3)
        .flat_map(|a| (1..3).flat_map(move |b| (2..5).map(move |c| (a * 20 + b * 5 + c) as u16)))
        .collect();
    assert_eq!(values(&out), want);
}

#[test]
fn planted_out_of_bounds_and_size_mismatch_raise() {
    let plan = compact(vec![3, 4]);
    let file = std::fs::File::open("/dev/null").unwrap();
    let mut out = vec![0u8; 8];
    let over = [Dim { start: 3, count: 1 }, Dim { start: 0, count: 4 }];
    assert!(matches!(
        read(&file, FileId::of(&file).unwrap(), &plan, &over, &mut out),
        Err(Error::Index(_))
    ));
    let rank = [Dim { start: 0, count: 1 }];
    assert!(matches!(
        read(&file, FileId::of(&file).unwrap(), &plan, &rank, &mut out),
        Err(Error::Index(_))
    ));
    let mut small = vec![0u8; 6];
    let row = [Dim { start: 0, count: 1 }, Dim { start: 0, count: 4 }];
    assert!(matches!(
        read(&file, FileId::of(&file).unwrap(), &plan, &row, &mut small),
        Err(Error::Value(_))
    ));
}

#[test]
fn unallocated_chunks_read_as_the_fill_value() {
    let mut plan = compact(vec![4, 4]);
    plan.layout = Layout::Chunked {
        dims: vec![2, 2],
        entries: HashMap::new(),
    };
    plan.fill = Some(7u16.to_le_bytes().to_vec());
    let file = std::fs::File::open("/dev/null").unwrap();
    let mut out = vec![0u8; 3 * 3 * 2];
    let sel = [Dim { start: 1, count: 3 }, Dim { start: 0, count: 3 }];
    read(&file, FileId::of(&file).unwrap(), &plan, &sel, &mut out).unwrap();
    assert_eq!(values(&out), vec![7u16; 9]);
}

#[test]
fn storage_messages_the_reader_cannot_honour_raise() {
    let external = HdfMessage::ExternalFiles(ExternalFilesMessage {
        heap_address: 0,
        slots: Vec::new(),
    });
    let shared_filters = HdfMessage::Shared(SharedMessage::SharedInOhdr {
        message_type: 0x0B,
        address: 64,
    });
    let unknown = HdfMessage::Unknown {
        type_id: 0x30,
        data: Vec::new(),
    };
    for m in [external, shared_filters, unknown] {
        let what = format!("{m:?}");
        assert!(
            matches!(storage("d", &[m], 4), Err(Error::Unsupported(_))),
            "{what} must raise"
        );
    }
    let inert = [
        HdfMessage::Nil,
        HdfMessage::Comment("c".into()),
        HdfMessage::ReferenceCount(1),
        HdfMessage::Unknown {
            type_id: 0x14,
            data: Vec::new(),
        },
    ];
    let (layout, filters, fill) = storage("d", &inert, 4).unwrap();
    assert!(layout.is_none() && filters.is_empty() && fill == Some(vec![0; 4]));
}

#[test]
fn unwritten_storage_without_a_defined_value_raises() {
    let mut plan = compact(vec![4, 4]);
    plan.layout = Layout::Chunked {
        dims: vec![2, 2],
        entries: HashMap::new(),
    };
    plan.fill = None; // fill_time=never
    let file = std::fs::File::open("/dev/null").unwrap();
    let sel = [Dim { start: 0, count: 2 }, Dim { start: 0, count: 2 }];
    let err = read(
        &file,
        FileId::of(&file).unwrap(),
        &plan,
        &sel,
        &mut [0u8; 8],
    )
    .unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m.contains("fill_time=never")));
}

#[test]
fn a_chunk_larger_than_its_file_can_back_is_refused_before_it_is_allocated() {
    use super::hdf5_filters::chunk_fits;
    // Unfiltered: the decoded bytes are file bytes.
    assert!(chunk_fits(4096, false, 1024, 0, 3072).is_ok());
    assert!(chunk_fits(4096, false, 1024, 0, 3073).is_err());
    assert!(chunk_fits(4096, false, u64::MAX, 0, 1).is_err());
    // Filtered: 100 stored bytes inflate to at most 103200.
    assert!(chunk_fits(4096, true, 1024, 100, 103_200).is_ok());
    assert!(chunk_fits(4096, true, 1024, 100, 1 << 30).is_err());
}

#[test]
fn long_contiguous_runs_match_index_arithmetic() {
    // Each selection has runs above the parallel split size; the value encodes its position.
    let (rows, cols, at) = (3u64, 6_000_000u64, 128u64);
    let value = |i: u64| (i.wrapping_mul(2_654_435_761) >> 16) as u16;
    let mut bytes = vec![0u8; at as usize];
    bytes.extend((0..rows * cols).flat_map(|i| value(i).to_le_bytes()));
    let path = std::env::temp_dir().join(format!("h5_long_runs_{}", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let mut plan = compact(vec![1]);
    plan.shape = vec![rows, cols];
    plan.layout = Layout::Contiguous(Some(at), rows * cols * 2);
    for (r0, nr, c0, nc) in [(0, rows, 0, cols), (1, 2, 0, cols), (0, rows, 7, 5_000_000)] {
        let sel = [(r0, nr), (c0, nc)].map(|(start, count)| Dim { start, count });
        let mut out = vec![0u8; (nr * nc * 2) as usize];
        read(&file, FileId::of(&file).unwrap(), &plan, &sel, &mut out).unwrap();
        let want = (r0..r0 + nr).flat_map(|r| (c0..c0 + nc).map(move |c| value(r * cols + c)));
        assert!(
            values(&out).into_iter().eq(want),
            "rows {r0}+{nr} cols {c0}+{nc}"
        );
    }
    std::fs::remove_file(path).unwrap();
}
