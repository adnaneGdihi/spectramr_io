//! The `ismrmrd` source's options and the geometry it hands its head. Its items are characterised
//! against the Python owner on h5py fixtures in `tests/unit/data/plane/datasets/test_ismrmrd.py`.

use super::super::core::dtype::DType;
use super::super::core::reader::Attr;
use super::super::sample::Meta;
use super::super::sample::precision::PrecisionPlan;
use super::family::{Key, Missing};
use super::index::Entry;
use super::ismrmrd::trajectory;
use super::ismrmrd_geometry::{Geometry, Scale, Size, encoded_size, xml_of};
use super::sources::parse;

fn options(im_size: Option<Meta>, scale: Meta) -> Vec<(String, Meta)> {
    let mut o = vec![
        (
            "include".into(),
            Meta::List(vec![Meta::Str("noise".into())]),
        ),
        ("trajectory_scale".into(), scale),
        ("paired_trajectory".into(), Meta::Bool(true)),
        ("precision".into(), Meta::Str("single".into())),
        ("compute".into(), Meta::None),
    ];
    if let Some(v) = im_size {
        o.push(("im_size".into(), v));
    }
    o
}

fn ints(v: &[i64]) -> Option<Meta> {
    Some(Meta::List(v.iter().copied().map(Meta::Int).collect()))
}

fn tau() -> Meta {
    Meta::Float(std::f64::consts::TAU)
}

fn recon() -> Meta {
    Meta::Str("reconspace".into())
}

/// A kasper-like header: encodedSpace 31644 x 1 (samples x 1), reconSpace 240 x 292 at 190 x 230 mm.
const KASPER: &str = "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>31644</x><y>1</y>\
    </matrixSize></encodedSpace><reconSpace><matrixSize><x>240</x><y>292</y></matrixSize>\
    <fieldOfView_mm><x>190</x><y>230</y></fieldOfView_mm></reconSpace></encoding></ismrmrdHeader>";

#[test]
fn the_source_reads_its_options_with_or_without_an_im_size() {
    for (size, scale) in [
        (None, tau()),
        (ints(&[190, 230]), tau()),
        (Some(recon()), recon()),
    ] {
        assert!(parse("ismrmrd", &options(size, scale)).is_ok());
    }
}

#[test]
fn an_im_size_that_is_not_two_positive_ints_or_reconspace_is_refused_at_parse() {
    for v in [
        ints(&[1, 2, 3]),
        ints(&[0, 5]),
        ints(&[4, -1]),
        Some(Meta::Str("encoded".into())),
    ] {
        let e = parse("ismrmrd", &options(v.clone(), tau()))
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains("ismrmrd.im_size must be [H, W] (two ints) or null; both positive"),
            "{v:?}: {e}"
        );
    }
}

#[test]
fn a_trajectory_scale_that_is_not_a_finite_float_or_reconspace_is_refused_at_parse() {
    for v in [
        Meta::Str("radians".into()),
        Meta::Float(f64::NAN),
        Meta::Int(6),
    ] {
        let e = parse("ismrmrd", &options(None, v.clone()))
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains("ismrmrd.trajectory_scale must be a finite float or"),
            "{v:?}: {e}"
        );
    }
    let absent: Vec<_> = options(None, tau())
        .into_iter()
        .filter(|(k, _)| k != "trajectory_scale")
        .collect();
    assert!(parse("ismrmrd", &absent).is_err());
}

#[test]
fn reconspace_hands_the_matrix_and_the_per_axis_spacing_in_metres() {
    let g = Geometry {
        size: Size::Recon,
        scale: Scale::Recon,
    };
    let (size, axes) = g.resolve(KASPER, 3, "f.h5").unwrap();
    assert_eq!(size, Meta::List(vec![Meta::Int(240), Meta::Int(292)]));
    let want = [190.0 / 240.0 / 1000.0, 230.0 / 292.0 / 1000.0];
    assert_eq!(
        axes,
        Meta::List(vec![
            Meta::Int(0),
            Meta::Int(1),
            Meta::Float(want[0]),
            Meta::Float(want[1])
        ])
    );
    let g = Geometry {
        size: Size::Fixed(8, 8),
        scale: Scale::Factor(2.0),
    };
    let (size, axes) = g.resolve(KASPER, 2, "f.h5").unwrap();
    assert_eq!(size, Meta::List(vec![Meta::Int(8), Meta::Int(8)]));
    assert_eq!(
        axes,
        Meta::List(vec![
            Meta::Int(0),
            Meta::Int(1),
            Meta::Float(2.0),
            Meta::Float(2.0)
        ])
    );
}

#[test]
fn a_reconspace_scale_on_another_image_size_or_without_a_recon_space_is_refused() {
    for size in [Size::Fixed(190, 230), Size::Encoded] {
        let g = Geometry {
            size,
            scale: Scale::Recon,
        };
        let e = g.resolve(KASPER, 3, "f.h5").unwrap_err().to_string();
        assert!(
            e.contains("fixes the voxel of f.h5's reconSpace matrix (240, 292)"),
            "{e}"
        );
    }
    let bare = "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>4</x><y>4</y></matrixSize>\
                </encodedSpace></encoding></ismrmrdHeader>";
    let g = Geometry {
        size: Size::Recon,
        scale: Scale::Factor(1.0),
    };
    let e = g.resolve(bare, 3, "f.h5").unwrap_err().to_string();
    assert!(
        e.contains("declares no reconSpace matrixSize and fieldOfView_mm"),
        "{e}"
    );
}

#[test]
fn a_numeric_scale_on_a_header_declaring_a_k_basis_is_refused_and_reconspace_is_not() {
    let basis = "<trajectoryDescription><userParameterString><name>kBasisType</name>\
                 <value>RotatedToSubjectSliceGeometry</value></userParameterString>\
                 </trajectoryDescription></encoding>";
    let slice_geometry = KASPER.replace("</encoding>", basis);
    let vf35 = Geometry {
        size: Size::Fixed(190, 230),
        scale: Scale::Factor(std::f64::consts::TAU),
    };
    let e = vf35
        .refuse_factor_on_basis(&slice_geometry, 3, "f.h5")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("f.h5 declares a kBasisType, so its k is in rad/m"),
        "{e}"
    );
    // No basis, a Cartesian file, or a reconspace scale: nothing to refuse at build.
    assert!(vf35.refuse_factor_on_basis(KASPER, 3, "f.h5").is_ok());
    assert!(
        vf35.refuse_factor_on_basis(&slice_geometry, 0, "f.h5")
            .is_ok()
    );
    let g = Geometry {
        size: Size::Recon,
        scale: Scale::Recon,
    };
    assert!(g.refuse_factor_on_basis(&slice_geometry, 3, "f.h5").is_ok());
    assert!(g.resolve(&slice_geometry, 3, "f.h5").is_ok());
}

#[test]
fn an_unknown_td_is_refused_naming_the_file() {
    let g = Geometry {
        size: Size::Recon,
        scale: Scale::Recon,
    };
    let e = g.resolve(KASPER, 13, "f.h5").unwrap_err().to_string();
    assert!(
        e.contains("f.h5: ISMRMRD trajectory of 13 dimensions"),
        "{e}"
    );
}

#[test]
fn an_entry_without_a_slice_is_refused_before_any_read() {
    let src = parse("ismrmrd", &options(None, tau())).unwrap();
    let key: Key = Err(Missing::Scope);
    let e = src
        .item(0, &Entry::new("/no/such.h5".into(), None), &key)
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("names no slice in 0..=65535 (None): the source serves one item per slice"),
        "{e}"
    );
}

#[test]
fn a_trajectory_that_is_not_float32_or_not_an_array_is_named() {
    let plan = PrecisionPlan::named("single", None).unwrap();
    let wide = vec![(
        "trajectory".to_owned(),
        Attr::Array(DType::F64, vec![2, 3, 2], vec![0u8; 96]),
    )];
    let e = trajectory(&wide, &plan, "f.h5").unwrap_err().to_string();
    assert!(
        e.contains("ISMRMRD trajectory of f.h5 is float64 [2, 3, 2], not float32"),
        "{e}"
    );
    let text = vec![("trajectory".to_owned(), Attr::Str("x".into()))];
    let e = trajectory(&text, &plan, "f.h5").unwrap_err().to_string();
    assert!(e.contains("is not an array"), "{e}");
    assert!(trajectory(&Vec::new(), &plan, "f.h5").unwrap().is_none());
}

#[test]
fn a_header_that_is_not_text_is_named_and_one_without_a_matrix_gives_the_owners_text() {
    let bytes = vec![("xml".to_owned(), Attr::Bytes(b"<x/>".to_vec()))];
    let e = xml_of(&bytes, "f.h5").unwrap_err().to_string();
    assert!(e.contains("ISMRMRD xml header of f.h5 is not text"), "{e}");
    let e = encoded_size(xml_of(&Vec::new(), "f.h5").unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("no im_size set and the XML header carries no encodedSpace"),
        "{e}"
    );
    let xml = "<ismrmrdHeader><encoding><encodedSpace><matrixSize><x>20</x><y>12</y>\
               </matrixSize></encodedSpace></encoding></ismrmrdHeader>";
    assert_eq!(encoded_size(xml).unwrap(), (20, 12));
}

#[test]
fn a_recon_option_given_to_the_source_itself_is_refused() {
    let mut o = options(None, tau());
    o.push(("density_compensation".into(), Meta::Str("none".into())));
    assert!(parse("ismrmrd", &o).is_err());
}
