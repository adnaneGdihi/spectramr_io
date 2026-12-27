//! `nifti_volume::volume` of a sliced read against a scalar reference: a slice of a 4-D
//! `(X, Y, Z, C)` file is its depth `Z` with every channel, a 3-D file's last axis as before.

use super::super::core::error::Error;
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::index::Entry;
use super::nifti_volume::volume;
use super::tests_files::{nifti, nifti_at, scratch, val};
use super::universal_image::{self, Format, Nifti};

fn plan() -> PrecisionPlan {
    PrecisionPlan::new(Mode::Single, None).unwrap()
}

fn read(path: &str, slice: Option<i64>) -> (Vec<usize>, Vec<f32>) {
    let (a, _) = volume(path, slice, &plan()).unwrap();
    (a.shape().to_vec(), a.view::<f32>().unwrap().to_vec())
}

#[test]
fn a_4d_slice_is_the_depth_with_every_channel() {
    let (x, y, z, c) = (4, 3, 5, 2);
    let path = nifti(&scratch("nv4d").join("v.nii"), &[x, y, z, c], &val);
    for k in 0..z {
        let (shape, got) = read(&path, Some(k as i64));
        assert_eq!(shape, [c, x, y, 1]);
        let want: Vec<f32> = (0..c)
            .flat_map(|ci| (0..x).flat_map(move |xi| (0..y).map(move |yi| val(&[xi, yi, k, ci]))))
            .collect();
        assert_eq!(got, want, "depth {k}");
    }
    let (_, last) = read(&path, Some(-1));
    assert_eq!(last, read(&path, Some(z as i64 - 1)).1);
}

#[test]
fn a_4d_slice_past_the_depth_is_an_index_error_not_a_channel_read() {
    // C = 6 > Z = 5: index 5 was a valid channel under the old last-axis read.
    let path = nifti(&scratch("nv4d_oob").join("v.nii"), &[4, 3, 5, 6], &val);
    assert!(matches!(
        volume(&path, Some(5), &plan()),
        Err(Error::Index(_))
    ));
}

#[test]
fn a_3d_slice_is_its_last_axis_as_before() {
    let (x, y, z) = (4, 3, 5);
    let path = nifti(&scratch("nv3d").join("v.nii"), &[x, y, z], &val);
    for k in 0..z {
        let (shape, got) = read(&path, Some(k as i64));
        assert_eq!(shape, [1, x, y, 1]);
        let want: Vec<f32> = (0..x)
            .flat_map(|xi| (0..y).map(move |yi| val(&[xi, yi, k])))
            .collect();
        assert_eq!(got, want, "depth {k}");
    }
}

#[test]
fn a_whole_4d_read_is_unchanged() {
    let (x, y, z, c) = (4, 3, 5, 2);
    let path = nifti(&scratch("nv4d_whole").join("v.nii"), &[x, y, z, c], &val);
    let (shape, got) = read(&path, None);
    assert_eq!(shape, [c, x, y, z]);
    assert_eq!(got[0], val(&[0, 0, 0, 0]));
    assert_eq!(*got.last().unwrap(), val(&[x - 1, y - 1, z - 1, c - 1]));
}

#[test]
fn a_target_on_another_grid_keeps_the_affine_of_its_file() {
    let dir = scratch("nv_pair");
    let own = [
        [2.0, 0.0, 0.0, 24.0],
        [0.0, 2.0, 0.0, -3.0],
        [0.0, 0.0, 5.0, 7.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut e = Entry::new(nifti(&dir.join("lf.nii"), &[4, 3, 5], &val), None);
    let target = nifti_at(&dir.join("hf.nii"), &[2, 6, 3], &own, &val);
    e.links.push(("target".into(), target));
    let got = universal_image::item(&e, &plan(), Nifti::READ).unwrap();
    assert_eq!(*got.subject.image("target").unwrap().affine(), own);
    assert_eq!(got.subject.image("image").unwrap().affine()[0][3], 0.0);
}
