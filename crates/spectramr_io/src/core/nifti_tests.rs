use super::super::nifti_data::{Opened, Select, open, read_input};
use super::*;

#[path = "nifti_tests/gzip.rs"]
mod gzip;
#[path = "nifti_tests/header.rs"]
mod header;
#[path = "nifti_tests/math.rs"]
mod math;
#[path = "nifti_tests/pair.rs"]
mod pair;
#[path = "nifti_tests/reads.rs"]
mod reads;
#[path = "nifti_tests/select.rs"]
mod select;

/// A single-file NIfTI-1 header (348 bytes + 4-byte extension flag) in either byte order.
fn header1(dims: &[i16], datatype: i16, be: bool, f: impl Fn(&mut Vec<u8>, bool)) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    let put = |h: &mut Vec<u8>, at: usize, b: &[u8]| {
        let mut b = b.to_vec();
        if be {
            b.reverse();
        }
        h[at..at + b.len()].copy_from_slice(&b);
    };
    put(&mut h, 0, &348i32.to_le_bytes());
    put(&mut h, 40, &(dims.len() as i16).to_le_bytes());
    for (i, d) in dims.iter().enumerate() {
        put(&mut h, 42 + 2 * i, &d.to_le_bytes());
    }
    put(&mut h, 70, &datatype.to_le_bytes());
    for i in 0..8 {
        put(&mut h, 76 + 4 * i, &1f32.to_le_bytes());
    }
    put(&mut h, 108, &352f32.to_le_bytes());
    put(&mut h, 112, &1f32.to_le_bytes());
    h[344..348].copy_from_slice(b"n+1\0");
    f(&mut h, be);
    h
}

fn set_f32(h: &mut [u8], at: usize, v: f32, be: bool) {
    let b = if be { v.to_be_bytes() } else { v.to_le_bytes() };
    h[at..at + 4].copy_from_slice(&b);
}

fn set_i16(h: &mut [u8], at: usize, v: i16, be: bool) {
    let b = if be { v.to_be_bytes() } else { v.to_le_bytes() };
    h[at..at + 2].copy_from_slice(&b);
}

fn open_path(p: &std::path::Path, sel: Select) -> Result<Opened> {
    open(read_input(p, sel)?, sel)
}
