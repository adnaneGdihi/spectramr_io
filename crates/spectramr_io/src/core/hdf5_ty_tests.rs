use super::*;
use hdf5_reader::io::Cursor;
use hdf5_reader::messages::datatype::parse_datatype_description;
use hdf5_reader::{Datatype, StringSize, VarLenKind};

fn field(name: &str, offset: usize, ty: Ty) -> Field {
    Field {
        name: name.into(),
        offset,
        ty,
    }
}

fn parsed(t: &Ty) -> (Datatype, u32) {
    t.check("t").unwrap();
    parse_datatype_description(&mut Cursor::new(&t.message().unwrap())).unwrap()
}

#[test]
fn a_compound_with_array_vlen_and_string_members_parses_back() {
    let t = Ty::Compound {
        size: 40,
        fields: vec![
            field("a", 0, Ty::Num(DType::U32, false)),
            field(
                "v",
                4,
                Ty::Array(Box::new(Ty::Num(DType::F32, false)), vec![3]),
            ),
            field("s", 16, Ty::Fixed(8)),
            field("q", 24, Ty::Seq(Box::new(Ty::Num(DType::F32, false)))),
        ],
    };
    let (dt, size) = parsed(&t);
    assert_eq!(size, 40);
    let Datatype::Compound { fields, .. } = dt else {
        panic!("not a compound");
    };
    let names: Vec<_> = fields
        .iter()
        .map(|f| (f.name.as_str(), f.byte_offset))
        .collect();
    assert_eq!(names, [("a", 0), ("v", 4), ("s", 16), ("q", 24)]);
    assert!(matches!(&fields[1].datatype, Datatype::Array { dims, .. } if dims == &[3]));
    assert!(matches!(
        &fields[2].datatype,
        Datatype::String {
            size: StringSize::Fixed(8),
            ..
        }
    ));
    assert!(matches!(
        &fields[3].datatype,
        Datatype::VarLen {
            kind: VarLenKind::Sequence,
            ..
        }
    ));
    let mut slots = Vec::new();
    t.slots(0, &mut slots).unwrap();
    assert_eq!(slots, [Slot { at: 24, item: 4 }]);
}

#[test]
fn the_offset_width_follows_the_record_size() {
    for size in [255usize, 256, 70_000] {
        let t = Ty::Compound {
            size,
            fields: vec![field("x", size - 4, Ty::Num(DType::U32, false))],
        };
        let Datatype::Compound { fields, .. } = parsed(&t).0 else {
            panic!("not a compound");
        };
        assert_eq!(fields[0].byte_offset as usize, size - 4);
    }
}

#[test]
fn malformed_types_are_refused() {
    let one = |name: &str, offset, size| Ty::Compound {
        size,
        fields: vec![field(name, offset, Ty::Num(DType::U32, false))],
    };
    assert!(one("", 0, 4).check("t").is_err());
    assert!(one("x", 2, 4).check("t").is_err());
    assert!(Ty::Fixed(0).check("t").is_err());
    let twice = Ty::Compound {
        size: 8,
        fields: vec![
            field("x", 0, Ty::Num(DType::U32, false)),
            field("x", 4, Ty::Num(DType::U32, false)),
        ],
    };
    assert!(twice.check("t").is_err());
    let overlap = Ty::Compound {
        size: 8,
        fields: vec![
            field("x", 0, Ty::Num(DType::U32, false)),
            field("y", 2, Ty::Num(DType::U32, false)),
        ],
    };
    assert!(overlap.check("t").is_err());
    let nested = Ty::Seq(Box::new(Ty::Str { utf8: true }));
    assert!(nested.slots(0, &mut Vec::new()).is_err());
}
