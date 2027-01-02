//! `steps::read_file` on `.npy` files: a Fortran-ordered file is served in C order with the
//! logical shape `numpy.load` reports, every element where the scalar reference puts it.

use super::super::core::dtype::DType;
use super::super::core::npy::Npy;
use super::super::core::npy_writer;
use super::steps::read_file;
use super::tests_files::{indices, scratch, val};

/// A float32 `.npy` of logical `shape` holding `val`, its bytes in Fortran or C order.
fn write(path: &std::path::Path, shape: &[usize], fortran: bool, big: bool) -> String {
    let mut out =
        npy_writer::header(&npy_writer::descr(DType::F32, big).unwrap(), fortran, shape).unwrap();
    for i in indices(shape, !fortran) {
        let v = val(&i);
        out.extend(if big {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        });
    }
    std::fs::write(path, out).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn a_fortran_npy_is_read_in_c_order_with_its_logical_shape() {
    let dir = scratch("steps_fortran");
    for shape in [vec![3, 4], vec![2, 3, 5], vec![2, 3, 4, 2], vec![7]] {
        for (fortran, big) in [(true, false), (true, true), (false, false), (false, true)] {
            let p = write(&dir.join("x.npy"), &shape, fortran, big);
            let a = read_file::<Npy>(&p).unwrap();
            assert_eq!(a.shape(), &shape[..]);
            let want: Vec<f32> = indices(&shape, true).iter().map(|i| val(i)).collect();
            let got = a.view::<f32>().unwrap();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "shape {shape:?} fortran {fortran} big {big}"
            );
        }
    }
    std::fs::remove_dir_all(dir).ok();
}
