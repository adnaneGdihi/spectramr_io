use super::super::sample::Meta;
use super::index::{Entry, Index};
use super::spacing::inplane_spacing;

fn sample_index() -> Index {
    let mut e = Entry::new("/d/a.h5".into(), Some(3));
    e.group = "subj-1".into();
    e.links.push(("target".into(), "/d/a_hf.h5".into()));
    e.derived.push((
        "voxel_spacing_mm".into(),
        Meta::Floats {
            shape: vec![2],
            values: vec![0.5, 0.25],
            f32: true,
        },
    ));
    e.meta.push(("has_target".into(), Meta::Bool(true)));
    e.meta.push(("contrast_idx".into(), Meta::Int(-2)));
    e.meta.push(("note".into(), Meta::Str("é".into())));
    e.meta.push((
        "nested".into(),
        Meta::Map(vec![(
            "k".into(),
            Meta::Tuple(vec![Meta::None, Meta::Float(-0.0), Meta::List(vec![])]),
        )]),
    ));
    let mut b = Entry::new("/d/b.h5".into(), None);
    b.group = "subj-1".into();
    Index {
        family: "universal".into(),
        options: vec![("coil_processing_mode".into(), Meta::Str("none".into()))],
        entries: vec![e, b],
    }
}

#[test]
fn index_round_trips_through_its_bytes() {
    let idx = sample_index();
    let back = Index::decode(&idx.encode()).unwrap();
    assert_eq!(back, idx);
    assert_eq!(back.digest(), idx.digest());
    assert_eq!(idx.groups(), vec![("subj-1".to_owned(), 2)]);
}

#[test]
fn digest_moves_with_any_field_and_keeps_entry_order() {
    let idx = sample_index();
    let mut other = idx.clone();
    other.entries.swap(0, 1);
    assert_ne!(other.digest(), idx.digest());
    let mut other = idx.clone();
    other.entries[0].slice = Some(4);
    assert_ne!(other.digest(), idx.digest());
    assert_eq!(idx.digest().len(), 64);
}

#[test]
fn corrupt_bytes_raise_instead_of_decoding() {
    let bytes = sample_index().encode();
    for cut in [0, 7, 9, bytes.len() / 2, bytes.len() - 1] {
        assert!(Index::decode(&bytes[..cut]).is_err(), "cut at {cut}");
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(Index::decode(&extra).is_err());
    assert!(sample_index().entry(2).is_err());
}

fn header(mx: usize, my: usize, mz: usize, fov: (f64, f64, f64)) -> String {
    format!(
        "<?xml version=\"1.0\"?><ismrmrdHeader xmlns=\"http://www.ismrm.org/ISMRMRD\"><encoding>\
         <reconSpace><matrixSize><x>{mx}</x><y>{my}</y><z>{mz}</z></matrixSize>\
         <fieldOfView_mm><x>{}</x><y>{}</y><z>{}</z></fieldOfView_mm></reconSpace>\
         </encoding></ismrmrdHeader>",
        fov.0, fov.1, fov.2
    )
}

#[test]
fn spacing_follows_the_owner_rules() {
    // Direct, a symmetric centre crop of the reconstruction, a 2-D multi-slice header.
    let h = header(64, 48, 1, (64.0, 96.0, 5.0));
    assert_eq!(inplane_spacing(&h, 12, 44, 60), Some([2.0, 1.0]));
    // Transposed: only the swapped mapping admits the array.
    assert_eq!(inplane_spacing(&h, 1, 60, 46), Some([1.0, 2.0]));
    // An odd crop, a too-small matrix, an unresolvable slice spacing, a header without geometry.
    assert_eq!(inplane_spacing(&h, 1, 47, 64), None);
    assert_eq!(inplane_spacing(&h, 1, 70, 70), None);
    assert_eq!(
        inplane_spacing(&header(64, 48, 3, (64.0, 96.0, 5.0)), 2, 48, 64),
        None
    );
    assert_eq!(inplane_spacing("<ismrmrdHeader/>", 1, 48, 64), None);
    // A spacing outside the plausible band (metres, not millimetres).
    assert_eq!(
        inplane_spacing(&header(64, 64, 1, (0.2, 0.2, 5.0)), 1, 64, 64),
        None
    );
}

#[test]
fn a_missing_link_is_noted_or_raised_by_the_declared_policy() {
    use super::steps::{Missing, read_links};
    let mut e = Entry::new("/nowhere/a.h5".into(), None);
    e.links.push(("rep".into(), "/nowhere/a.h5".into()));
    e.links.push(("other".into(), "/nowhere/b.h5".into()));
    let get = |_: &str| -> super::super::core::error::Result<_> { Ok(None) };
    let noted = read_links(&e, "rep", "kspace", Missing::Note, get).unwrap();
    assert_eq!((noted.n_links, noted.arrays.len()), (1, 0));
    assert!(noted.failures[0].starts_with("a.h5: FileNotFoundError: "));
    assert!(read_links(&e, "rep", "kspace", Missing::Raise, get).is_err());
}

#[test]
fn a_family_reads_only_the_options_it_declares() {
    use super::options::Options;
    let all = vec![("grid".to_owned(), Meta::Int(1))];
    let o = Options::new("probe", &all, &[("grid", true)]);
    assert_eq!(o.int("grid").unwrap(), 1);
    assert!(o.int("nu").is_err());
    assert!(!o.given("nu"));
    assert!(o.finish().is_err());
}

/// A valid value for each option a registered family declares (the owners' shells pass these).
fn declared_value(name: &str) -> Meta {
    let s = |v: &str| Meta::Str(v.to_owned());
    match name {
        "grid" => Meta::List(vec![Meta::Int(8), Meta::Int(8), Meta::Int(4)]),
        "voxel_size_mm" => Meta::List(vec![Meta::Float(1.0); 3]),
        "resolution" => Meta::Int(16),
        "n_steps" => Meta::Int(10),
        "frames" | "coils" | "background_order" | "seed_offset" => Meta::Int(2),
        "vessels" => Meta::Int(1),
        "frame_axis" | "total_frames" => Meta::Int(3),
        "target_source" => s("self"),
        "max_skip_attempts" => Meta::Int(10),
        "sampling_pattern" => s("kt_vd_gaussian"),
        "encoding_scheme" => s("four_point_reference"),
        "split" => s("train"),
        "views" => s("none"),
        "role_dims" => Meta::List(
            (0..11)
                .map(|r| {
                    Meta::Int(if r == 7 {
                        0
                    } else if r == 8 {
                        1
                    } else {
                        -1
                    })
                })
                .collect(),
        ),
        "patch" => Meta::List(vec![Meta::Int(4), Meta::Int(4), Meta::Int(1)]),
        "pairs" => s("first"),
        "coil_processing_mode" => s("none"),
        "rss_volume_pairing" => s("zero_imag"),
        "target_mode" => s("complex_mean"),
        "nex_fallback" => s("all_reps"),
        "precision" => s("single"),
        "units" => s("physical"),
        "target_maps" => Meta::List(vec![s("t1")]),
        "kspace_roles" => Meta::List(vec![s("input")]),
        "compute" => Meta::None,
        "use_repetitions"
        | "nex_target_exclude_input"
        | "emit_alternate_input"
        | "emit_heldout_repetitions"
        | "emit_target_alt"
        | "repetition_stack"
        | "skip_nan_samples" => Meta::Bool(false),
        "acceleration" => Meta::Float(2.0),
        "peak_velocity" | "venc" | "final_time" | "f_const" | "smoothness" => Meta::Float(1.0),
        "nu" => Meta::Float(0.01),
        "length_scale" | "background_amplitude" | "center_fraction" => Meta::Float(0.2),
        "sampling_sigma" => Meta::Float(0.3),
        "noise_std" => Meta::Float(0.0),
        _ => Meta::Float(0.5),
    }
}

#[test]
fn every_registered_family_builds_from_exactly_its_required_options() {
    for name in super::family::names() {
        let given: Vec<(String, Meta)> = super::family::declared(name)
            .unwrap()
            .iter()
            .filter(|(_, required)| *required)
            .map(|(n, _)| ((*n).to_owned(), declared_value(n)))
            .collect();
        if let Err(e) = super::family::parse(name, &given) {
            panic!("{name} refused its declared options: {e}");
        }
    }
}

#[test]
fn fastmri_composable_reads_its_three_plan_axes() {
    let mut given: Vec<(String, Meta)> = super::family::declared("universal_fastmri_h5")
        .unwrap()
        .iter()
        .filter(|(_, required)| *required)
        .map(|(n, _)| ((*n).to_owned(), declared_value(n)))
        .collect();
    given.retain(|(n, _)| n != "coil_processing_mode");
    given.push((
        "coil_processing_mode".to_owned(),
        Meta::Str("composable".into()),
    ));
    for (axis, value) in [
        ("coil_combine", "sense"),
        ("coil_domain", "kspace"),
        ("coil_channels", "magnitude"),
    ] {
        given.push((axis.to_owned(), Meta::Str(value.into())));
    }
    if let Err(e) = super::family::parse("universal_fastmri_h5", &given) {
        panic!("composable fastMRI refused its plan axes: {e}");
    }
}
