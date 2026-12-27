use super::super::dicom_acq::Acq;
use super::super::dicom_label::{Label, Part};
use super::super::dicom_tags::Plane;
use super::*;

fn image(z: f64, instance: i64, acq: Acq, part: Option<Part>) -> Header {
    Header {
        src: Source::file(format!("f{instance:03}.dcm")),
        instance: Some(instance),
        rows: 4,
        cols: 3,
        frames: 1,
        bits_alloc: 16,
        bits_stored: 16,
        series_uid: "1.2".into(),
        planes: vec![Plane {
            ipp: Some([0.0, 0.0, z]),
            iop: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            ps: Some([1.0, 1.0]),
            rescale: None,
        }]
        .into(),
        acqs: vec![acq].into(),
        labels: vec![Label {
            part,
            ..Label::default()
        }]
        .into(),
        ..Header::default()
    }
}

fn names_of(files: &[Header]) -> Vec<String> {
    let g = split(files).unwrap();
    assert!(g.iter().all(|g| g.slices.len() == 2), "two slices each");
    g.into_iter().map(|g| g.name).collect()
}

fn series(kinds: &[(Acq, Option<Part>)]) -> Vec<Header> {
    let mut out = Vec::new();
    for (a, p) in kinds {
        for z in [0.0, 3.0] {
            out.push(image(z, out.len() as i64 + 1, a.clone(), *p));
        }
    }
    out
}

#[test]
fn names_say_what_differs() {
    let te = |v| Acq {
        te: Some(v),
        ..Acq::default()
    };
    let m = Some(Part::Magnitude);
    let p = Some(Part::Phase);
    assert_eq!(names_of(&series(&[(te(5.0), None)])), ["volume"]);
    assert_eq!(
        names_of(&series(&[
            (te(5.0), m),
            (te(5.0), p),
            (te(2.5), m),
            (te(2.5), p)
        ])),
        [
            "echo2_magnitude",
            "echo2_phase",
            "echo1_magnitude",
            "echo1_phase"
        ]
    );
    let b = |v, g: Option<[f64; 3]>| Acq {
        b_value: Some(v),
        gradient: g,
        ..Acq::default()
    };
    let (x, y) = (Some([1.0, 0.0, 0.0]), Some([0.0, 1.0, 0.0]));
    let dwi = [b(0.0, None), b(1000.0, y), b(0.0, None), b(1000.0, x)];
    assert_eq!(
        names_of(&series(&dwi.map(|a| (a, None)))),
        ["b0_t1", "b1000_dir1", "b0_t2", "b1000_dir2"]
    );
}

#[test]
fn an_incomplete_time_point_raises() {
    let mut files = series(&[(Acq::default(), None), (Acq::default(), None)]);
    assert_eq!(names_of(&files), ["t1", "t2"]);
    files.pop();
    let e = split(&files)
        .err()
        .expect("one slice is missing")
        .to_string();
    assert!(e.contains("incomplete"), "{e}");
}

#[test]
fn an_inversion_time_per_slice_does_not_split_a_volume() {
    let ti = |v| Acq {
        ti: Some(v),
        ..Acq::default()
    };
    let mut files = vec![image(0.0, 1, ti(50.0), None), image(3.0, 2, ti(90.0), None)];
    assert_eq!(names_of(&files), ["volume"]);
    for (z, t) in [(0.0, 90.0), (3.0, 50.0)] {
        files.push(image(z, files.len() as i64 + 1, ti(t), None));
    }
    assert_eq!(names_of(&files), ["ti1", "ti2"]);
}
