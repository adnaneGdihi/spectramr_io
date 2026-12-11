use super::*;
use hdf5_reader::io::Cursor;
use hdf5_reader::messages::datatype::parse_datatype_description;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

// `h5t.py_create(np.dtype(...)).encode()[2:]`, h5py 3.16 on HDF5 2.0.0.
const H5PY: [(DType, &str); 12] = [
    (DType::I8, "100800000100000000000800"),
    (DType::U8, "100000000100000000000800"),
    (DType::I16, "100800000200000000001000"),
    (DType::U16, "100000000200000000001000"),
    (DType::I32, "100800000400000000002000"),
    (DType::U32, "100000000400000000002000"),
    (DType::I64, "100800000800000000004000"),
    (DType::U64, "100000000800000000004000"),
    (DType::F16, "11200f0002000000000010000a05000a0f000000"),
    (DType::F32, "11201f000400000000002000170800177f000000"),
    (DType::F64, "11203f000800000000004000340b0034ff030000"),
    (
        DType::Bool,
        "180200000100000010080000010000000000080046414c534500000054525545000000000001",
    ),
];

const F32: &str = "11201f000400000000002000170800177f000000";
const F64: &str = "11203f000800000000004000340b0034ff030000";

fn complex_hex(width: u32, part: &str) -> String {
    let field = |name: &str, off: u32| {
        format!(
            "{name}00000000000000{}{}{part}",
            hex(&off.to_le_bytes()),
            "00".repeat(28)
        )
    };
    format!(
        "16020000{}{}{}",
        hex(&(2 * width).to_le_bytes()),
        field("72", 0),
        field("69", width)
    )
}

#[test]
fn every_message_is_the_one_h5py_writes() {
    for (dt, want) in H5PY {
        assert_eq!(hex(&type_message(dt, false).unwrap()), want, "{dt:?}");
    }
    assert_eq!(
        hex(&type_message(DType::C64, false).unwrap()),
        complex_hex(4, F32)
    );
    assert_eq!(
        hex(&type_message(DType::C128, false).unwrap()),
        complex_hex(8, F64)
    );
    // h5py encodes the memory type (8-byte pointer); on disk the element is length, heap address
    // and index, 16 bytes, over the same uint8 base.
    assert_eq!(
        hex(&vlen_string_message(true)),
        "1901010010000000100000000100000000000800"
    );
}

#[test]
fn every_message_parses_back_to_its_element_type() {
    let all = [H5PY.map(|(d, _)| d).to_vec(), vec![DType::C64, DType::C128]].concat();
    for dt in all {
        let m = type_message(dt, false).unwrap();
        let (parsed, size) = parse_datatype_description(&mut Cursor::new(&m)).unwrap();
        assert_eq!((elem_of(&parsed).unwrap(), size as usize), (dt, dt.size()));
    }
}

#[test]
fn types_the_reader_refuses_are_refused() {
    assert!(matches!(
        type_message(DType::BF16, false),
        Err(Error::Unsupported(_))
    ));
}
