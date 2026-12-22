//! `volume` layout `fmri` against a scalar reference: the 4-D frames-first layout, `_center_fit`, ranks
//! other than 4 as read, thread independence and the refusals.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::sample::Meta;
use super::index::Entry;
use super::tests_files::{
    index, indices, item, nifti, no_scope, npy, one_vs_four, options as base_options, scratch, val,
};

/// The common options under `volume` with `layout` picking `fmri` (formerly `fmri_volume`).
fn options(extra: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o = base_options(extra);
    o.push(("layout".into(), Meta::Str("fmri".into())));
    o
}

fn entry(path: &str) -> Entry {
    let mut e = Entry::new(path.into(), None);
    e.meta = vec![
        ("source_path".into(), Meta::Str(path.into())),
        ("tr".into(), Meta::Float(2.0)),
        ("phase_encode_axis".into(), Meta::Int(-1)),
    ];
    e
}

fn image(paths: &[String], extra: &[(&str, Meta)], i: usize) -> (Vec<usize>, Vec<f32>) {
    let entries = paths.iter().map(|p| entry(p)).collect();
    let idx = index("volume", options(extra), entries);
    let it = item(&idx, i, &no_scope()).unwrap();
    assert_eq!(
        it.order,
        ["image", "source_path", "tr", "phase_encode_axis"]
    );
    let (a, _) = it.subject.array("image").unwrap();
    (a.shape().to_vec(), a.view::<f32>().unwrap().to_vec())
}

/// `_center_fit` of one axis: the source index of output `j`, or `None` where padded.
fn src_of(s: usize, d: usize, j: usize) -> Option<usize> {
    if s >= d {
        Some(j + (s - d) / 2)
    } else {
        j.checked_sub((d - s) / 2).filter(|&k| k < s)
    }
}

/// The owner's 4-D `image` of a volume holding `val`, fitted to `fit`: `(T, X, Y, Z)`.
fn reference(shape: [usize; 4], fit: [usize; 4]) -> Vec<f32> {
    let out = [fit[3], fit[0], fit[1], fit[2]];
    indices(&out, true)
        .iter()
        .map(|o| {
            let nat = [o[1], o[2], o[3], o[0]];
            let src: Option<Vec<usize>> =
                (0..4).map(|a| src_of(shape[a], fit[a], nat[a])).collect();
            src.map_or(0.0, |s| val(&s))
        })
        .collect()
}

#[test]
fn a_4d_volume_is_served_frames_first_from_nifti_and_npy() {
    let d = scratch("fmri_4d");
    let shape = [3usize, 4, 2, 5];
    let paths = [
        nifti(&d.join("a.nii"), &shape, &val),
        npy(&d.join("b.npy"), &shape, DType::F32, &val),
        npy(&d.join("c.npy"), &shape, DType::F64, &val),
    ];
    for i in 0..3 {
        let (sh, got) = image(&paths, &[], i);
        assert_eq!(sh, [5, 3, 4, 2]);
        assert_eq!(got, reference(shape, shape), "item {i}");
    }
}

#[test]
fn target_shape_crops_and_pads_with_the_odd_voxel_after() {
    let d = scratch("fmri_fit");
    let shape = [3usize, 4, 2, 5];
    let fit = [6usize, 1, 3, 4];
    let paths = [
        nifti(&d.join("a.nii.gz"), &shape, &val),
        npy(&d.join("b.npy"), &shape, DType::F32, &val),
    ];
    let ts = Meta::List(fit.iter().map(|&v| Meta::Int(v as i64)).collect());
    for i in 0..2 {
        let (sh, got) = image(&paths, &[("target_shape", ts.clone())], i);
        assert_eq!(sh, [4, 6, 1, 3]);
        assert_eq!(got, reference(shape, fit), "item {i}");
    }
}

#[test]
fn another_rank_is_served_as_read() {
    let d = scratch("fmri_3d");
    let shape = [3usize, 4, 2];
    let paths = [
        nifti(&d.join("a.nii"), &shape, &val),
        npy(&d.join("b.npy"), &shape, DType::F32, &val),
    ];
    let want: Vec<f32> = indices(&shape, true).iter().map(|i| val(i)).collect();
    for i in 0..2 {
        let (sh, got) = image(&paths, &[], i);
        assert_eq!((sh.as_slice(), &got), (&shape[..], &want));
    }
}

#[test]
fn one_and_four_threads_serve_the_same_bytes() {
    let d = scratch("fmri_threads");
    let shape = [5usize, 4, 3, 6];
    let entries = (0..6)
        .map(|k| {
            entry(&nifti(&d.join(format!("v{k}.nii")), &shape, &|i| {
                val(i) + k as f32
            }))
        })
        .collect();
    let ts = Meta::List([4, 5, 3, 7].map(Meta::Int).to_vec());
    let idx = index("volume", options(&[("target_shape", ts)]), entries);
    one_vs_four(&idx, 6, &no_scope(), "image");
}

#[test]
fn missing_corrupt_files_and_bad_options_raise() {
    let d = scratch("fmri_bad");
    let good = nifti(&d.join("g.nii"), &[3, 4, 2, 5], &val);
    let cut = d.join("cut.nii");
    std::fs::write(&cut, &std::fs::read(&good).unwrap()[..400]).unwrap();
    let paths = [
        d.join("absent.nii").to_string_lossy().into_owned(),
        cut.to_string_lossy().into_owned(),
    ];
    for i in 0..2 {
        let idx = index(
            "volume",
            options(&[]),
            paths.iter().map(|p| entry(p)).collect(),
        );
        match item(&idx, i, &no_scope()) {
            Err(Error::Runtime(m)) => assert!(m.starts_with("fmri_dataset: cannot read volume")),
            other => panic!("item {i}: {:?}", other.map(|_| ())),
        }
    }
    let three = Meta::List([1, 2, 3].map(Meta::Int).to_vec());
    let flat = nifti(&d.join("flat.nii"), &[3, 4, 2], &val);
    let bad = [("target_shape", three), ("bogus", Meta::Int(1))];
    for (k, v) in bad {
        let idx = index("volume", options(&[(k, v)]), vec![entry(&good)]);
        assert!(
            matches!(item(&idx, 0, &no_scope()), Err(Error::Value(_))),
            "{k}"
        );
    }
    // The head stage owns the size check: three sizes, or a negative one, refused by CentredFit.
    for sizes in [&[1i64, 2, 3][..], &[1, -2, 3, 4][..]] {
        let ts = Meta::List(sizes.iter().map(|&v| Meta::Int(v)).collect());
        let idx = index(
            "volume",
            options(&[("target_shape", ts)]),
            vec![entry(&good)],
        );
        match item(&idx, 0, &no_scope()) {
            Err(Error::Value(m)) => assert!(m.contains("CentredFit shape must be 4 sizes"), "{m}"),
            other => panic!("{sizes:?}: {:?}", other.map(|_| ())),
        }
    }
    let ts = Meta::List([1, 2, 3, 4].map(Meta::Int).to_vec());
    let idx = index(
        "volume",
        options(&[("target_shape", ts)]),
        vec![entry(&flat)],
    );
    assert!(matches!(
        item(&idx, 0, &no_scope()),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn a_grid_link_is_served_as_float32_after_the_stamps_and_a_bad_one_raises() {
    let d = scratch("fmri_grid");
    let vol = nifti(&d.join("v.nii"), &[3, 4, 2, 5], &val);
    let grid = npy(&d.join("g.npy"), &[6, 7], DType::F64, &|i| val(i) / 3.0);
    let mut e = entry(&vol);
    e.links = vec![("grid".into(), grid)];
    let idx = index("volume", options(&[]), vec![e.clone()]);
    let it = item(&idx, 0, &no_scope()).unwrap();
    let key = "_cortex_flatten_grid_override";
    assert_eq!(it.order.last().map(String::as_str), Some(key));
    let (g, _) = it.subject.array(key).unwrap();
    let want: Vec<f32> = indices(&[6, 7], true)
        .iter()
        .map(|i| f64::from(val(i) / 3.0) as f32)
        .collect();
    assert_eq!(
        (g.shape(), g.view::<f32>().unwrap()),
        (&[6, 7][..], &want[..])
    );
    let bad = d.join("bad.npy");
    std::fs::write(&bad, b"not an npy").unwrap();
    e.links = vec![("grid".into(), bad.to_string_lossy().into_owned())];
    let idx = index("volume", options(&[]), vec![e]);
    assert!(matches!(
        item(&idx, 0, &no_scope()),
        Err(Error::Io(m)) if m.starts_with("cortical surface: npy read failed")
    ));
}

/// The grid served for a companion `path`, or its error.
fn served_grid(vol: &str, path: &std::path::Path) -> Result<(Vec<usize>, Vec<f32>), Error> {
    let mut e = entry(vol);
    e.links = vec![("grid".into(), path.to_string_lossy().into_owned())];
    let it = item(&index("volume", options(&[]), vec![e]), 0, &no_scope())?;
    let (g, _) = it.subject.array("_cortex_flatten_grid_override").unwrap();
    Ok((g.shape().to_vec(), g.view::<f32>().unwrap().to_vec()))
}

/// A CIFTI-2 file holding `data` with the first of `dims` (after the four ones) fastest.
fn cifti(path: &std::path::Path, dims: &[i64], data: &[f32]) {
    let xml = b"<CIFTI Version=\"2\"></CIFTI>";
    let size = (xml.len() + 8).next_multiple_of(16);
    let mut h = vec![0u8; 544];
    let mut put = |at: usize, b: &[u8]| h[at..at + b.len()].copy_from_slice(b);
    put(0, &540i32.to_le_bytes());
    put(4, b"n+2\0\r\n\x1a\n");
    put(12, &16i16.to_le_bytes());
    put(14, &32i16.to_le_bytes());
    put(16, &(4 + dims.len() as i64).to_le_bytes());
    for (i, d) in [1i64; 4].iter().chain(dims).enumerate() {
        put(24 + 8 * i, &d.to_le_bytes());
    }
    put(168, &((544 + size) as i64).to_le_bytes());
    put(176, &1f64.to_le_bytes());
    put(540, &[1]);
    h.extend((size as i32).to_le_bytes());
    h.extend(32i32.to_le_bytes());
    h.extend(xml);
    h.resize(544 + size, 0);
    h.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(path, h).unwrap();
}

#[test]
fn gifti_and_cifti_grids_are_served_in_c_order_and_a_morph_file_is_refused() {
    let d = scratch("fmri_surface");
    let vol = nifti(&d.join("v.nii"), &[3, 4, 2, 5], &val);
    let gii = |order: &str, text: &str| {
        format!(
            "<GIFTI Version=\"1.0\"><DataArray Intent=\"NIFTI_INTENT_NONE\" \
             DataType=\"NIFTI_TYPE_FLOAT32\" ArrayIndexingOrder=\"{order}\" Dimensionality=\"2\" \
             Dim0=\"2\" Dim1=\"3\" Encoding=\"ASCII\" Endian=\"LittleEndian\">\
             <Data>{text}</Data></DataArray></GIFTI>"
        )
    };
    let want = (vec![2, 3], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let (row, col) = (d.join("r.gii"), d.join("c.GII"));
    std::fs::write(&row, gii("RowMajorOrder", "0 1 2 3 4 5")).unwrap();
    std::fs::write(&col, gii("ColumnMajorOrder", "0 3 1 4 2 5")).unwrap();
    let dscalar = d.join("g_cortex_flatten.dscalar.nii");
    cifti(&dscalar, &[2, 3], &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    for p in [&row, &col, &dscalar] {
        assert_eq!(served_grid(&vol, p).unwrap(), want, "{p:?}");
    }
    let (bad, curv) = (d.join("bad.gii"), d.join("lh.curv"));
    std::fs::write(&bad, "<GIFTI><oops").unwrap();
    std::fs::write(&curv, b"x").unwrap();
    assert!(matches!(served_grid(&vol, &bad),
        Err(Error::Io(m)) if m.starts_with("cortical surface: GIFTI read failed")));
    assert!(matches!(served_grid(&vol, &curv),
        Err(Error::Unsupported(m)) if m.contains("one scalar per vertex")));
}

#[test]
fn an_npy_suffix_is_read_in_any_case() {
    let d = scratch("fmri_case");
    let paths = [npy(&d.join("a.NPY"), &[3, 4, 2, 5], DType::F32, &val)];
    assert_eq!(image(&paths, &[], 0).0, [5, 3, 4, 2]);
}
