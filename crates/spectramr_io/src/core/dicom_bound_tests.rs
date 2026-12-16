//! Planted header bounds: a zero dimension or BitsAllocated with a huge NumberOfFrames, with and
//! without a shared functional group (the group makes `planes` allocate per frame).

use super::super::dicom::read_header;
use super::super::dicom_source::Source;
use super::tests::{scratch, write_with};
use dicom_core::value::{DataSetSequence, PrimitiveValue};
use dicom_core::{DataElement, VR};
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;

#[test]
fn zero_or_bad_dimensions_raise_before_per_frame_planes_are_sized() {
    let dir = scratch("bound_planted");
    let cases = [
        (tags::ROWS, 0u16, "Rows x Columns"),
        (tags::COLUMNS, 0, "Rows x Columns"),
        (tags::BITS_ALLOCATED, 0, "BitsAllocated"),
        (tags::COLUMNS, 1, "exceeds the file"),
    ];
    for shared in [false, true] {
        for (tag, value, expect) in cases {
            let p = write_with(&dir, "b.dcm", tags::NUMBER_OF_FRAMES, VR::IS, "4294967295");
            let mut obj = dicom_object::open_file(&p).unwrap();
            obj.put(DataElement::new(tag, VR::US, PrimitiveValue::from(value)));
            if tag == tags::COLUMNS {
                obj.put(DataElement::new(
                    tags::ROWS,
                    VR::US,
                    PrimitiveValue::from(1u16),
                ));
                obj.put(DataElement::new(
                    tags::BITS_ALLOCATED,
                    VR::US,
                    PrimitiveValue::from(8u16),
                ));
                obj.put(DataElement::new(
                    tags::BITS_STORED,
                    VR::US,
                    PrimitiveValue::from(8u16),
                ));
                obj.put(DataElement::new(
                    tags::HIGH_BIT,
                    VR::US,
                    PrimitiveValue::from(7u16),
                ));
            }
            if shared {
                let empty = DataSetSequence::from(vec![InMemDicomObject::new_empty()]);
                obj.put(DataElement::new(
                    tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE,
                    VR::SQ,
                    empty,
                ));
            }
            obj.write_to_file(&p).unwrap();
            let err = read_header(&Source::file(&p), false).expect_err("must raise");
            let msg = err.to_string();
            assert!(msg.contains(expect), "{tag} shared={shared}: {msg}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
